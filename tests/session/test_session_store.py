import json
from unittest.mock import MagicMock

import pytest

from kohaku.session import Session, SessionManager
from kohaku.session.manager import SessionStore
from kohaku.session.model_selection import SESSION_MODEL_PRESET_METADATA_KEY


def test_manager_delegates_persistence_to_store(tmp_path) -> None:
    stored = Session(key="cli:test")
    stored.add_message("user", "hello")
    payload = {
        "key": stored.key,
        "created_at": stored.created_at.isoformat(),
        "updated_at": stored.updated_at.isoformat(),
        "metadata": {},
        "messages": stored.messages,
    }
    metadata = {
        "key": stored.key,
        "created_at": stored.created_at.isoformat(),
        "updated_at": stored.updated_at.isoformat(),
        "metadata": {},
    }
    listing = [
        {
            "key": stored.key,
            "created_at": stored.created_at.isoformat(),
            "updated_at": stored.updated_at.isoformat(),
            "title": "",
            "preview": "hello",
            "path": "session.db",
        }
    ]
    store = MagicMock(spec=SessionStore)
    store.load.return_value = stored
    store.read.return_value = payload
    store.read_metadata.return_value = metadata
    store.list_sessions.return_value = listing
    store.delete.return_value = True
    manager = SessionManager(tmp_path, store=store)

    assert manager.get_or_create(stored.key) is stored
    assert manager.get_or_create(stored.key) is stored
    store.load.assert_called_once_with(stored.key)

    manager.save(stored, fsync=True)
    store.save.assert_called_once_with(stored, fsync=True)
    assert manager.read_session_file(stored.key) == payload
    assert manager.read_session_metadata(stored.key) == metadata
    assert manager.list_sessions() == listing

    assert manager.delete_session(stored.key) is True
    store.delete.assert_called_once_with(stored.key)
    assert manager.get_cached(stored.key) is None


def test_manager_renames_model_preset_in_live_and_persisted_sessions(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    sessions_root = tmp_path / "sessions"
    manager = SessionManager(workspace, sessions_root=sessions_root)
    selected = manager.get_or_create("websocket:selected")
    selected.metadata[SESSION_MODEL_PRESET_METADATA_KEY] = "openai"
    manager.save(selected)
    other = manager.get_or_create("websocket:other")
    other.metadata[SESSION_MODEL_PRESET_METADATA_KEY] = "backup"
    manager.save(other)
    transient = manager.get_or_create_transient("websocket:temporary")
    transient.metadata[SESSION_MODEL_PRESET_METADATA_KEY] = "openai"

    assert manager.rename_model_preset("openai", "Codex") == 2
    assert selected.metadata[SESSION_MODEL_PRESET_METADATA_KEY] == "Codex"
    assert transient.metadata[SESSION_MODEL_PRESET_METADATA_KEY] == "Codex"

    reloaded = SessionManager(workspace, sessions_root=sessions_root)
    assert (
        reloaded.get_or_create("websocket:selected").metadata[
            SESSION_MODEL_PRESET_METADATA_KEY
        ]
        == "Codex"
    )
    assert (
        reloaded.get_or_create("websocket:other").metadata[
            SESSION_MODEL_PRESET_METADATA_KEY
        ]
        == "backup"
    )


def test_read_session_snapshot_does_not_populate_runtime_cache(tmp_path) -> None:
    stored = Session(key="websocket:context")
    store = MagicMock(spec=SessionStore)
    store.load.return_value = stored
    manager = SessionManager(tmp_path, store=store)

    assert manager.read_session_snapshot(stored.key) is stored
    assert manager.get_cached(stored.key) is None
    store.load.assert_called_once_with(stored.key)


def test_manager_preserves_full_session_before_store_save(tmp_path) -> None:
    store = MagicMock(spec=SessionStore)
    manager = SessionManager(tmp_path, store=store)
    session = Session(
        key="cli:large",
        messages=[
            {
                "role": "user" if index % 2 == 0 else "assistant",
                "content": str(index),
            }
            for index in range(2_001)
        ],
    )

    manager.save(session)

    assert len(session.messages) == 2_001
    assert session.messages[0]["content"] == "0"
    assert session.messages[-1]["content"] == "2000"
    store.save.assert_called_once_with(session, fsync=False)


def test_runtime_checkpoint_does_not_rewrite_long_session(tmp_path) -> None:
    manager = SessionManager(tmp_path)
    session = manager.get_or_create("websocket:long")
    for index in range(256):
        session.add_message("user", f"{index}:" + "x" * 4096)
    manager.save(session)

    main_path = manager._get_session_path(session.key)
    main_before = main_path.read_bytes()
    stat_before = main_path.stat()
    session.metadata["runtime_checkpoint"] = {
        "phase": "tools_completed",
        "assistant_message": {"role": "assistant", "content": "working"},
        "completed_tool_results": [],
        "pending_tool_calls": [],
    }

    manager.save_runtime_checkpoint(session)

    checkpoint_path = manager._get_runtime_checkpoint_path(session.key)
    assert main_path.read_bytes() == main_before
    assert main_path.stat().st_ino == stat_before.st_ino
    assert main_path.stat().st_mtime_ns == stat_before.st_mtime_ns
    assert checkpoint_path.stat().st_size < len(main_before) // 100

    restored = SessionManager(tmp_path).get_or_create(session.key)
    assert restored.metadata["runtime_checkpoint"]["phase"] == "tools_completed"


def test_load_migrates_legacy_write_stdin_history(tmp_path) -> None:
    manager = SessionManager(tmp_path)
    session = manager.get_or_create("websocket:legacy-exec")
    session.messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {
                        "name": "write_stdin",
                        "arguments": json.dumps(
                            {
                                "session_id": "abc",
                                "chars": "yes\n",
                                "wait_for": "ready",
                                "wait_timeout_ms": 5000,
                                "yield_time_ms": 0,
                                "max_output_tokens": 1000,
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "name": "write_stdin",
            "content": "ready",
        },
    ]
    manager.save(session)

    restored = SessionManager(tmp_path).get_or_create(session.key)
    function = restored.messages[0]["tool_calls"][0]["function"]
    arguments = json.loads(function["arguments"])

    assert function["name"] == "exec_session"
    assert arguments == {
        "session_id": "abc",
        "wait_for": "ready",
        "input": "yes\n",
        "timeout_ms": 5000,
    }
    assert restored.messages[1]["name"] == "exec_session"


def test_load_migrates_legacy_write_stdin_runtime_checkpoint(tmp_path) -> None:
    manager = SessionManager(tmp_path)
    session = manager.get_or_create("websocket:legacy-checkpoint")
    session.add_message("user", "continue")
    manager.save(session)
    legacy_call = {
        "id": "call-1",
        "type": "function",
        "function": {
            "name": "write_stdin",
            "arguments": {"session_id": "abc", "chars": "", "yield_time_ms": 1000},
        },
    }
    session.metadata["runtime_checkpoint"] = {
        "phase": "awaiting_tools",
        "assistant_message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [legacy_call],
        },
        "completed_tool_results": [],
        "pending_tool_calls": [legacy_call],
    }
    manager.save_runtime_checkpoint(session)

    restored = SessionManager(tmp_path).get_or_create(session.key)
    checkpoint = restored.metadata["runtime_checkpoint"]
    pending_function = checkpoint["pending_tool_calls"][0]["function"]

    assert pending_function == {
        "name": "exec_session",
        "arguments": {"session_id": "abc", "input": "", "timeout_ms": 1000},
    }
    assert checkpoint["assistant_message"]["tool_calls"][0]["function"] == pending_function


def test_completed_session_supersedes_stale_checkpoint(tmp_path) -> None:
    manager = SessionManager(tmp_path)
    session = manager.get_or_create("websocket:completed")
    session.add_message("user", "question")
    manager.save(session)
    session.metadata["runtime_checkpoint"] = {"phase": "awaiting_tools"}
    manager.save_runtime_checkpoint(session)
    checkpoint_path = manager._get_runtime_checkpoint_path(session.key)
    stale_checkpoint = checkpoint_path.read_bytes()

    session.metadata.pop("runtime_checkpoint")
    session.add_message("assistant", "answer")
    manager.save(session)
    assert not checkpoint_path.exists()

    # Emulate a process dying after the main record was committed but before an
    # obsolete sidecar could be removed. The base fingerprint keeps it stale.
    checkpoint_path.write_bytes(stale_checkpoint)
    restored = SessionManager(tmp_path).get_or_create(session.key)
    assert "runtime_checkpoint" not in restored.metadata
    assert restored.messages[-1]["content"] == "answer"
    assert not checkpoint_path.exists()


def test_delete_session_removes_runtime_checkpoint(tmp_path) -> None:
    manager = SessionManager(tmp_path)
    session = manager.get_or_create("websocket:delete")
    session.add_message("user", "question")
    manager.save(session)
    session.metadata["runtime_checkpoint"] = {"phase": "awaiting_tools"}
    manager.save_runtime_checkpoint(session)
    checkpoint_path = manager._get_runtime_checkpoint_path(session.key)
    assert checkpoint_path.exists()

    assert manager.delete_session(session.key) is True
    assert not checkpoint_path.exists()


def test_invalid_runtime_checkpoint_is_discarded(tmp_path) -> None:
    manager = SessionManager(tmp_path)
    session = manager.get_or_create("websocket:invalid-checkpoint")
    session.add_message("user", "question")
    manager.save(session)
    checkpoint_path = manager._get_runtime_checkpoint_path(session.key)
    checkpoint_path.write_text("{truncated", encoding="utf-8")

    restored = SessionManager(tmp_path).get_or_create(session.key)

    assert "runtime_checkpoint" not in restored.metadata
    assert not checkpoint_path.exists()


def _inject_provider_state_record(path, record) -> None:
    """Write the retired bound-state record the way older versions placed it."""
    header, *rows = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([header, json.dumps(record), *rows]) + "\n", encoding="utf-8")


_LEGACY_PROVIDER_STATE_RECORDS = [
    pytest.param(
        {
            "_type": "provider_state",
            "state": {
                "kind": "openai_responses",
                "provider": "openai:test",
                "model": "test-model",
                "version": 1,
                "payload": {"response_id": "private-response"},
                "pending_messages": [],
            },
        },
        id="well-formed",
    ),
    pytest.param({"_type": "provider_state", "state": {"unrecognised": True}}, id="unrecognised"),
    pytest.param({"_type": "provider_state"}, id="empty"),
]


@pytest.mark.parametrize("record", _LEGACY_PROVIDER_STATE_RECORDS)
def test_legacy_provider_state_record_is_ignored_and_never_rewritten(tmp_path, record) -> None:
    manager = SessionManager(tmp_path)
    session = manager.get_or_create("websocket:legacy-state")
    session.add_message("user", "question")
    session.add_message("assistant", "answer")
    manager.save(session)
    path = manager._get_session_path(session.key)
    _inject_provider_state_record(path, record)
    assert "provider_state" in path.read_text(encoding="utf-8")

    restored = SessionManager(tmp_path).get_or_create(session.key)
    assert [row["content"] for row in restored.messages] == ["question", "answer"]
    assert not hasattr(restored, "provider_state")
    payload = manager.read_session_file(session.key)
    assert payload is not None
    assert [row["content"] for row in payload["messages"]] == ["question", "answer"]

    restored.add_message("user", "follow-up")
    SessionManager(tmp_path).save(restored)
    rewritten = path.read_text(encoding="utf-8")
    assert "provider_state" not in rewritten
    assert "private-response" not in rewritten
    reloaded = SessionManager(tmp_path).get_or_create(session.key)
    assert [row["content"] for row in reloaded.messages] == ["question", "answer", "follow-up"]


def test_legacy_provider_state_record_is_skipped_by_repair(tmp_path) -> None:
    manager = SessionManager(tmp_path)
    session = manager.get_or_create("websocket:legacy-repair")
    session.add_message("user", "question")
    manager.save(session)
    path = manager._get_session_path(session.key)
    _inject_provider_state_record(path, _LEGACY_PROVIDER_STATE_RECORDS[0].values[0])
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("{not json\n")

    repaired = manager._jsonl_store.repair(session.key)

    assert repaired is not None
    assert [row["content"] for row in repaired.messages] == ["question"]
    assert not hasattr(repaired, "provider_state")


def test_new_runtime_checkpoint_is_v2_with_null_provider_state(tmp_path) -> None:
    manager = SessionManager(tmp_path)
    session = manager.get_or_create("websocket:checkpoint-write")
    session.add_message("user", "question")
    manager.save(session)
    session.metadata["runtime_checkpoint"] = {"phase": "awaiting_tools"}

    manager.save_runtime_checkpoint(session)

    raw = json.loads(manager._get_runtime_checkpoint_path(session.key).read_text(encoding="utf-8"))
    # An older binary still requires every key, so the retired field stays as null.
    assert raw["version"] == 2
    assert "provider_state" in raw
    assert raw["provider_state"] is None
    assert raw["checkpoint"] == {"phase": "awaiting_tools"}
    restored = SessionManager(tmp_path).get_or_create(session.key)
    assert restored.metadata["runtime_checkpoint"] == {"phase": "awaiting_tools"}
    assert not hasattr(restored, "provider_state")


def test_v2_checkpoint_with_non_null_provider_state_is_ignored(tmp_path) -> None:
    from kohaku.session.recovery import restore_runtime_checkpoint

    manager = SessionManager(tmp_path)
    session = manager.get_or_create("websocket:checkpoint-read")
    session.add_message("user", "question")
    manager.save(session)
    checkpoint = {
        "phase": "final_response",
        "assistant_message": {"role": "assistant", "content": "answer"},
        "completed_tool_results": [],
        "pending_tool_calls": [],
        # Retired marker written by older versions; it must not change recovery.
        "provider_state_checkpoint_version": "v1",
    }
    session.metadata["runtime_checkpoint"] = checkpoint
    manager.save_runtime_checkpoint(session)
    sidecar = manager._get_runtime_checkpoint_path(session.key)
    raw = json.loads(sidecar.read_text(encoding="utf-8"))
    assert raw["version"] == 2
    raw["provider_state"] = {
        "kind": "openai_responses",
        "provider": "openai:test",
        "model": "test-model",
        "version": 1,
        "payload": {"response_id": "private-response"},
        "pending_messages": [],
    }
    sidecar.write_text(json.dumps(raw), encoding="utf-8")

    restored = SessionManager(tmp_path).get_or_create(session.key)

    assert restored.metadata["runtime_checkpoint"] == checkpoint
    assert not hasattr(restored, "provider_state")
    assert restore_runtime_checkpoint(restored) is True
    assert restored.messages[-1]["content"] == "answer"
    assert "runtime_checkpoint" not in restored.metadata
    assert not hasattr(restored, "provider_state")
    # An unrelated save drops the sidecar without carrying the old value anywhere.
    SessionManager(tmp_path).save(restored)
    assert "private-response" not in manager._get_session_path(session.key).read_text(encoding="utf-8")


def test_v2_checkpoint_with_malformed_provider_state_is_ignored(tmp_path) -> None:
    manager = SessionManager(tmp_path)
    session = manager.get_or_create("websocket:checkpoint-malformed")
    session.add_message("user", "question")
    manager.save(session)
    session.metadata["runtime_checkpoint"] = {"phase": "awaiting_tools"}
    manager.save_runtime_checkpoint(session)
    sidecar = manager._get_runtime_checkpoint_path(session.key)
    raw = json.loads(sidecar.read_text(encoding="utf-8"))
    raw["provider_state"] = {"not": "a state record"}
    sidecar.write_text(json.dumps(raw), encoding="utf-8")

    restored = SessionManager(tmp_path).get_or_create(session.key)

    assert restored.metadata["runtime_checkpoint"] == {"phase": "awaiting_tools"}
    assert not hasattr(restored, "provider_state")
