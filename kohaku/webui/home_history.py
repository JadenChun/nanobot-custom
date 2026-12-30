"""Keep Home conversation references separate from editable sidebar preferences."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kohaku.webui.session_identity import is_valid_webui_chat_id, webui_chat_id


def _path() -> Path:
    from kohaku.webui.sidebar_state import webui_sidebar_state_path

    return webui_sidebar_state_path().with_name("home-history.db")


def project_home(state: dict[str, Any]) -> dict[str, Any]:
    path = _path()
    if path.exists():
        with closing(sqlite3.connect(path)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='home'").fetchone():
                return state
            row = db.execute("SELECT revision, current_key, model FROM home").fetchone()
            if row:
                state.update(home_revision=row[0], home_session_key=row[1], home_model=row[2])
    return state


def archived_keys() -> set[str]:
    path = _path()
    if not path.exists():
        return set()
    with closing(sqlite3.connect(path)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='history'").fetchone():
            return set()
        return {row[0] for row in db.execute("SELECT session_key FROM history")}


def is_archived(key: str) -> bool:
    path = _path()
    if not key.startswith("websocket:") or not path.exists():
        return False
    with closing(sqlite3.connect(path)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='history'").fetchone():
            return False
        return (
            db.execute("SELECT 1 FROM history WHERE session_key=?", (key,)).fetchone() is not None
        )


def can_read_archive(sessions: Any, key: str, caller: str | None) -> bool:
    """Check the source lifetime before returning historical content to Home."""
    if not is_archived(key):
        return True
    with closing(sqlite3.connect(_path())) as db:
        home = db.execute("SELECT current_key, namespace FROM home").fetchone()
        if not caller or caller != home[0] or sessions.sessions_dir.name != home[1]:
            return False
    return archive_matches(sessions, key)


def archive_matches(sessions: Any, key: str) -> bool:
    with closing(sqlite3.connect(_path())) as db:
        source = json.loads(
            db.execute(
                "SELECT source FROM history WHERE session_key=?",
                (key,),
            ).fetchone()[0]
        )
    actual = source_stamp(sessions, key)
    return bool(
        actual
        and all(
            actual[k] == source[k]
            for k in (
                "store_identity",
                "incarnation",
                "generation",
            )
        )
    )


def source_stamp(sessions: Any, key: str | None) -> dict[str, Any] | None:
    if not key:
        return None
    saved = sessions.read_saved_source_metadata(key)
    if not saved or not saved.webui:
        return None
    source = saved.state
    return dict(
        store_identity=source.store_identity,
        incarnation=source.incarnation,
        generation=source.generation,
        revision=source.revision,
    )


def home_request(
    sessions: Any,
    action: str,
    payload: dict[str, Any],
    *,
    busy: bool = False,
    issued_key: str | None = None,
) -> dict[str, Any]:
    """Serialize Home changes with source admission. Never reset or copy a source."""
    from kohaku.webui.session_list_index import HAS_HISTORY_FIELD, list_webui_sessions
    from kohaku.webui.sidebar_state import (
        _SIDEBAR_STATE_WRITE_LOCK,
        read_webui_sidebar_state,
    )
    from kohaku.webui.workspaces import _session_has_active_turn

    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with sessions.locked_session_files(), _SIDEBAR_STATE_WRITE_LOCK:
        with closing(sqlite3.connect(path)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS home (id INTEGER PRIMARY KEY, revision INTEGER,"
                " current_key TEXT, model TEXT, namespace TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS history (session_key TEXT PRIMARY KEY,"
                " revision INTEGER UNIQUE, cleared_at TEXT, title TEXT, source TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS receipts (id TEXT PRIMARY KEY, request TEXT,"
                " revision INTEGER, current_key TEXT)"
            )
            namespace = sessions.sessions_dir.name
            home = db.execute("SELECT * FROM home WHERE id=1").fetchone()
            if home is None:
                legacy = read_webui_sidebar_state(strict=True).get("home_session_key")
                if legacy and (
                    not is_valid_webui_chat_id(webui_chat_id(legacy))
                    or not source_stamp(sessions, legacy)
                ):
                    legacy = None
                db.execute("INSERT INTO home VALUES (1, 0, ?, NULL, ?)", (legacy, namespace))
                home = db.execute("SELECT * FROM home WHERE id=1").fetchone()
            if home["namespace"] != namespace:
                raise ValueError("home_store_changed")
            current = home["current_key"]
            revision = home["revision"]
            if action == "home.history":
                before = int(payload.get("before", revision + 1))
                rows = db.execute(
                    "SELECT session_key, revision, cleared_at, title FROM history "
                    "WHERE revision < ? ORDER BY revision DESC LIMIT 31",
                    (before,),
                ).fetchall()
                return dict(
                    home_revision=revision,
                    home_session_key=current,
                    home_model=home["model"],
                    source=source_stamp(sessions, current),
                    items=[dict(r) for r in rows[:30]],
                    before=rows[29]["revision"] if len(rows) > 30 else None,
                )

            key = payload.get("session_key")
            op = payload.get("operation_id")
            if (
                not isinstance(key, str)
                or not is_valid_webui_chat_id(webui_chat_id(key))
                or not isinstance(op, str)
                or not 1 <= len(op) <= 128
            ):
                raise ValueError("invalid_home_request")
            request = json.dumps([action, payload], sort_keys=True)
            prior = db.execute("SELECT * FROM receipts WHERE id=?", (op,)).fetchone()
            if prior:
                if prior["request"] != request:
                    raise ValueError("home_operation_conflict")
                return dict(
                    home_revision=prior["revision"],
                    home_session_key=prior["current_key"],
                    archived_key=key if action == "home.clear" else None,
                )
            if type(payload.get("revision")) is not int or revision != payload["revision"]:
                raise ValueError("home_changed")
            if action == "home.claim":
                if (
                    current
                    or key != issued_key
                    or db.execute(
                        "SELECT 1 FROM history WHERE session_key=?",
                        (key,),
                    ).fetchone()
                ):
                    raise ValueError("home_changed")
                current = key
            elif action == "home.clear":
                if key != current:
                    raise ValueError("home_changed")
                saved = sessions.read_saved_source_metadata(key)
                stamp = source_stamp(sessions, key)
                if not saved or not stamp or stamp != payload.get("source"):
                    raise ValueError("home_changed")
                if (
                    busy
                    or saved.recovery_required
                    or saved.has_execution_lease
                    or _session_has_active_turn(
                        sessions,
                        key,
                        key.split(":", 1)[1],
                    )
                ):
                    raise ValueError("home_busy")
                row = next((r for r in list_webui_sessions(sessions) if r.get("key") == key), None)
                if not row or not row.get(HAS_HISTORY_FIELD):
                    raise ValueError("home_empty")
                title = str(row.get("title") or row.get("preview") or "Kohaku")[:120]
                model = payload.get("model")
                if model is not None and (not isinstance(model, str) or len(model) > 256):
                    raise ValueError("invalid_home_model")
                db.execute(
                    "INSERT INTO history VALUES (?, ?, ?, ?, ?)",
                    (
                        key,
                        revision + 1,
                        datetime.now(timezone.utc).isoformat(),
                        title,
                        json.dumps(stamp),
                    ),
                )
                db.execute("UPDATE home SET model=?", (model,))
                current = None
            else:
                raise ValueError("invalid_home_action")
            db.execute("UPDATE home SET revision=?, current_key=?", (revision + 1, current))
            db.execute(
                "INSERT INTO receipts VALUES (?, ?, ?, ?)", (op, request, revision + 1, current)
            )
            return dict(
                home_revision=revision + 1,
                home_session_key=current,
                archived_key=key if action == "home.clear" else None,
            )
