"""Append-only WebUI display transcript (JSONL), separate from agent session."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import time
import uuid
from contextlib import AbstractContextManager, suppress
from pathlib import Path, PurePosixPath
from posixpath import normpath
from typing import Any, Callable, Literal, Mapping, NamedTuple, Sequence, cast
from urllib.parse import quote, unquote, urlparse

from loguru import logger

from kohaku.attachments.context import media_paths_for_message
from kohaku.bus.events import CommittedUserInput
from kohaku.config.paths import get_webui_dir
from kohaku.providers.base import ContextUsageSnapshot
from kohaku.runtime_context import public_history_message
from kohaku.session.automation_turns import is_automation_kind
from kohaku.session.harness_binding import is_external_harness
from kohaku.session.history_visibility import is_hidden_history_message
from kohaku.session.manager import SessionManager
from kohaku.session.mode_storage import SessionModeError
from kohaku.session.source_store import SourceSnapshot, SourceState
from kohaku.webui.metadata import (
    WEBUI_DISPLAY_ANSWER_EVENT_ID_KEY,
    WEBUI_DISPLAY_SOURCE_KEY,
    WEBUI_MESSAGE_SOURCE_METADATA_KEY,
    WEBUI_TURN_METADATA_KEY,
)
from kohaku.webui.outbound_wire import (
    DELEGATED_CHILD_DISPLAY_TEXT_LIMITS,
    DELEGATED_CHILD_RUN_TOTAL_FIELDS,
    DELEGATED_CHILD_RUN_TOTAL_STATES,
    delegated_child_display_fields,
    delegated_child_run_total,
)
from kohaku.webui.session_identity import webui_chat_id, webui_session_key

WEBUI_TRANSCRIPT_SCHEMA_VERSION = 3
WEBUI_FORK_MARKER_EVENT = "fork_marker"
WEBUI_TRANSCRIPT_INCOMPLETE_KEY = "transcript_incomplete"
_MAX_TRANSCRIPT_FILE_BYTES = 8 * 1024 * 1024
_ACTIVE_TRANSCRIPT_ROTATE_BYTES = 2 * 1024 * 1024
_TARGET_ACTIVE_TRANSCRIPT_BYTES = _ACTIVE_TRANSCRIPT_ROTATE_BYTES // 2
_TRANSCRIPT_SEGMENT_MANIFEST_VERSION = 3
_LEGACY_TRANSCRIPT_SEGMENT_MANIFEST_VERSION = 2
_TRANSCRIPT_ROTATION_INTENT_VERSION = 1
_TRANSCRIPT_ROTATION_INTENT_NAME = "rotation.json"
_TRANSCRIPT_ACTIVE_CHUNK_ID = "active"
_TRANSCRIPT_SEGMENT_RE = re.compile(r"^\d{6}\.jsonl$")
_DEFAULT_TRANSCRIPT_PAGE_LIMIT = 160
_MAX_TRANSCRIPT_PAGE_LIMIT = 1000
_MAX_PENDING_TRANSCRIPT_DELETIONS = 256
# The no-query replay path uses the same bounded page budget as paginated
# reads. Older history remains reachable through the returned page cursor.
_NO_QUERY_TRANSCRIPT_PAGE_LIMIT = _MAX_TRANSCRIPT_PAGE_LIMIT
_WEBUI_TURN_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_WEBUI_REPLAY_IDENTITY_KEY = "_webui_replay_identity"
_RECORD_ORIGIN = "_webui_source_origin"
_PROMPT_SOURCE_EVENT = "_webui_source_prompt_id"
_TEXT_SOURCE_REF_KEY = "_webui_text_ref"
_PROMPT_PREVIEW_KEY = "prompt_preview"
TRANSCRIPT_RECORD_ORIGIN_KEY = _RECORD_ORIGIN
TRANSCRIPT_PROMPT_SOURCE_EVENT_KEY = _PROMPT_SOURCE_EVENT
TRANSCRIPT_TEXT_SOURCE_REF_KEY = _TEXT_SOURCE_REF_KEY
TRANSCRIPT_SEGMENT_MANIFEST_VERSION = _TRANSCRIPT_SEGMENT_MANIFEST_VERSION
LEGACY_TRANSCRIPT_SEGMENT_MANIFEST_VERSION = _LEGACY_TRANSCRIPT_SEGMENT_MANIFEST_VERSION
_MARKDOWN_LOCAL_IMAGE_RE = re.compile(
    r"!\[([^\]]*)\]\((<[^>]+>|[^)\s]+)(\s+(?:\"[^\"]*\"|'[^']*'))?\)"
)
_INLINE_MARKDOWN_IMAGE_EXTS: frozenset[str] = frozenset({
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".svg",
})
_INLINE_MARKDOWN_VIDEO_EXTS: frozenset[str] = frozenset({
    ".mp4",
    ".mov",
    ".webm",
})
_INLINE_MARKDOWN_MEDIA_EXTS = _INLINE_MARKDOWN_IMAGE_EXTS | _INLINE_MARKDOWN_VIDEO_EXTS
_FILE_EDIT_TOOL_NAMES: frozenset[str] = frozenset({
    "write_file",
    "edit_file",
    "apply_patch",
})
_TURN_DISPLAY_EVENTS: frozenset[str] = frozenset({
    "reasoning_delta",
    "reasoning_end",
    "delta",
    "stream_end",
    "message",
    "file_edit",
    "turn_end",
})
MAX_SESSION_MENTIONS = 8
_SESSION_MENTION_NAME_RE = re.compile(r"^[\w-]+$")
_SESSION_HANDLE_ID_RE = re.compile(r"^handle_[0-9a-f]{32}$")


def _sanitize_turn_usage(value: object) -> dict[str, int] | None:
    if not isinstance(value, dict):
        return None
    data = cast(dict[object, object], value)
    return {
        key: item
        for key, item in data.items()
        if isinstance(key, str)
        and isinstance(item, int)
        and not isinstance(item, bool)
        and item >= 0
    }


def rewrite_local_markdown_images(
    text: str,
    *,
    workspace_path: Path,
    sign_path: Callable[[Path], Mapping[str, Any] | None],
    allow_external: bool = False,
) -> str:
    """Rewrite markdown media paths to signed WebUI media URLs.

    Paths outside the workspace are considered only when *allow_external* is
    set; the caller's signer still performs the final managed-read check.
    """
    if "![" not in text:
        return text

    def resolve_url(raw_url: str) -> str | None:
        url = raw_url.strip()
        if url.startswith("<") and url.endswith(">"):
            url = url[1:-1].strip()
        if not url or url.startswith(("/api/media/", "#")):
            return None
        parsed = urlparse(url)
        if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
            return None
        path_text = unquote(url)
        if Path(path_text).suffix.lower() not in _INLINE_MARKDOWN_MEDIA_EXTS:
            return None
        candidate = Path(path_text).expanduser()
        if not candidate.is_absolute():
            candidate = workspace_path / candidate
        try:
            resolved = candidate.resolve(strict=False)
            if not allow_external:
                resolved.relative_to(workspace_path)
        except (OSError, ValueError):
            return None
        if not resolved.is_file():
            return None
        signed = sign_path(resolved)
        return str(signed.get("url")) if signed and signed.get("url") else None

    def replace(match: re.Match[str]) -> str:
        signed_url = resolve_url(match.group(2))
        if not signed_url:
            return match.group(0)
        title = match.group(3) or ""
        return f"![{match.group(1)}]({signed_url}{title})"

    return _MARKDOWN_LOCAL_IMAGE_RE.sub(replace, text)


def _media_kind_from_name(name: str) -> str:
    ext = Path(name).suffix.lower()
    if ext in _INLINE_MARKDOWN_IMAGE_EXTS:
        return "image"
    if ext in _INLINE_MARKDOWN_VIDEO_EXTS:
        return "video"
    return "file"


def _transcript_stem(session_key: str) -> str:
    """Collision-resistant, reversible transcript filename stem."""
    return SessionManager.storage_key(session_key)


def _legacy_transcript_stem(session_key: str) -> str:
    return SessionManager.safe_key(session_key)


def _transcript_chat_id(session_key: str) -> str:
    return session_key.split(":", 1)[1] if ":" in session_key else session_key


def _legacy_transcript_path(session_key: str) -> Path:
    return get_webui_dir() / f"{_legacy_transcript_stem(session_key)}.jsonl"


def _legacy_transcript_segments_dir(session_key: str) -> Path:
    return get_webui_dir() / f"{_legacy_transcript_stem(session_key)}.segments"


def _jsonl_chat_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict):
                    row = cast(dict[str, Any], value)
                    chat_id = row.get("chat_id")
                    if isinstance(chat_id, str) and chat_id:
                        ids.add(chat_id)
    except OSError:
        return set()
    return ids


def _legacy_owner(path: Path, session_key: str) -> str:
    if not path.is_file():
        return "absent"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = None
    expected = _transcript_chat_id(session_key)
    if isinstance(payload, dict):
        row = cast(dict[str, Any], payload)
        chat_id = row.get("chat_id")
        if isinstance(chat_id, str) and chat_id:
            return "own" if chat_id == expected else "other"
        return "ambiguous"
    ids = _jsonl_chat_ids(path)
    if not ids:
        return "ambiguous"
    if ids == {expected}:
        return "own"
    return "mixed" if expected in ids else "other"


def _legacy_dir_owner(directory: Path, session_key: str) -> str:
    if not directory.is_dir():
        return "absent"
    ids: set[str] = set()
    for path in sorted(directory.glob("*.jsonl")):
        ids.update(_jsonl_chat_ids(path))
    if not ids:
        return "ambiguous"
    expected = _transcript_chat_id(session_key)
    if ids == {expected}:
        return "own"
    return "mixed" if expected in ids else "other"


def _write_manifest_json(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _rewrite_manifest_active_name(
    directory: Path,
    *,
    old_stem: str,
    new_stem: str,
) -> None:
    manifest_path = directory / "manifest.json"
    try:
        raw = manifest_path.read_text(encoding="utf-8")
        payload = json.loads(raw)
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(payload, dict):
        return
    data = cast(dict[str, Any], payload)
    active_name = data.get("active_name")
    if not isinstance(active_name, str) or not active_name.startswith(old_stem):
        return
    new_name = new_stem + active_name[len(old_stem):]
    old_active = get_webui_dir() / active_name
    new_active = get_webui_dir() / new_name
    if old_active.is_file() and not new_active.exists():
        os.replace(old_active, new_active)
    data["active_name"] = new_name
    _write_manifest_json(manifest_path, data)


def _migrate_legacy_transcript(session_key: str) -> None:
    """Move one unambiguous legacy transcript to its collision-free identity."""
    new_path = webui_transcript_path(session_key)
    new_dir = webui_transcript_segments_dir(session_key)
    if new_path.exists() or new_dir.exists():
        return
    old_path = _legacy_transcript_path(session_key)
    old_dir = _legacy_transcript_segments_dir(session_key)
    root_owner = _legacy_owner(old_path, session_key)
    dir_owner = _legacy_dir_owner(old_dir, session_key)
    if root_owner in {"other", "mixed"} or dir_owner in {"other", "mixed"}:
        logger.warning(
            "Quarantining colliding legacy transcript for {}",
            session_key,
        )
    old_stem = _legacy_transcript_stem(session_key)
    new_stem = _transcript_stem(session_key)
    if dir_owner == "own" and old_dir.is_dir() and not new_dir.exists():
        os.replace(old_dir, new_dir)
        _rewrite_manifest_active_name(
            new_dir,
            old_stem=old_stem,
            new_stem=new_stem,
        )
    if root_owner == "own" and old_path.is_file() and not new_path.exists():
        os.replace(old_path, new_path)


def active_transcript_path(session_key: str) -> Path:
    """Return the committed active transcript file for this session."""
    _migrate_legacy_transcript(session_key)
    _entries, active_name = _read_segment_manifest_state(session_key)
    if active_name:
        return get_webui_dir() / active_name
    return webui_transcript_path(session_key)


def webui_transcript_path(session_key: str) -> Path:
    stem = _transcript_stem(session_key)
    return get_webui_dir() / f"{stem}.jsonl"


def webui_transcript_segments_dir(session_key: str) -> Path:
    stem = _transcript_stem(session_key)
    return get_webui_dir() / f"{stem}.segments"


def _webui_transcript_manifest_path(session_key: str) -> Path:
    return webui_transcript_segments_dir(session_key) / "manifest.json"


def _legacy_webui_thread_path(session_key: str) -> Path:
    stem = _legacy_transcript_stem(session_key)
    return get_webui_dir() / f"{stem}.json"


class _TranscriptTurnRef(NamedTuple):
    ordinal: int
    records: list[dict[str, Any]]


class _TranscriptChunkRef(NamedTuple):
    chunk_id: str
    start_ordinal: int
    turn_count: int
    user_count: int


class _SessionBackfillTurn(NamedTuple):
    user_event: dict[str, Any]
    assistant_signature: tuple[str, ...]
    assistant_records: tuple[dict[str, Any], ...]


def _record_json_line(record: dict[str, Any]) -> str:
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))


_DELEGATED_CHILD_LIFETIME_FIELDS = (
    "parent_session_key",
    "parent_store_identity",
    "parent_incarnation",
    "parent_generation",
    "root_key",
    "root_store_identity",
    "root_incarnation",
    "root_generation",
    "child_session_key",
    "child_store_identity",
    "child_incarnation",
    "child_generation",
)
_DELEGATED_CHILD_CANONICAL_FIELDS = (
    "parent_session_key",
    "child_session_key",
    "child_id",
    "profile",
    "state",
    "outcome",
    "runtime_generation",
    "task_label",
    "task_label_truncated",
    "result_summary",
    "result_summary_truncated",
    "parent_run_id",
    "child_run_id",
    "parent_store_identity",
    "parent_incarnation",
    "parent_generation",
    "root_key",
    "root_store_identity",
    "root_incarnation",
    "root_generation",
    "child_store_identity",
    "child_incarnation",
    "child_generation",
    "run_sequence",
    "state_sequence",
    "control_epoch",
    "holds_capacity",
    "can_stop",
    "owned_work",
    "pending_approval_id",
    "blocked_run_id",
    "result_disposition",
    "harness",
    "spawn_call_id",
)


def _delegated_child_lifetime(
    child: Mapping[str, Any],
) -> tuple[object, ...] | None:
    values: list[object] = []
    for name in _DELEGATED_CHILD_LIFETIME_FIELDS:
        value = child.get(name)
        if name.endswith("_generation"):
            if type(value) is not int or value < 0:
                return None
        elif not isinstance(value, str) or not value:
            return None
        values.append(value)
    return tuple(values)


def _delegated_child_version(child: Mapping[str, Any]) -> tuple[int, int]:
    run_sequence = child.get("run_sequence")
    state_sequence = child.get("state_sequence")
    return (
        run_sequence if type(run_sequence) is int and run_sequence >= 0 else 0,
        state_sequence if type(state_sequence) is int and state_sequence >= 0 else 0,
    )


def _delegated_child_facts(child: Mapping[str, Any]) -> tuple[object, ...]:
    return tuple(child.get(name) for name in _DELEGATED_CHILD_CANONICAL_FIELDS)


def validate_retained_transcript_record(row: dict[str, object]) -> None:
    """Qualify known durable display rows without replay normalization/repair."""
    supported = {
        "user", "message", "delta", "reasoning_delta", "reasoning_end", "stream_end",
        "turn_end", "file_edit", "fork_marker", "delegated_child", "context_compaction", "context_usage",
        "goal_state", "goal_status", "session_updated", "user_message", "error",
        "runtime_model_updated", "turn_model_updated",
    }
    event = row.get("event")
    version = row.get("schemaVersion", row.get("schema_version", WEBUI_TRANSCRIPT_SCHEMA_VERSION))
    if (event not in supported or type(version) is not int
            or version != WEBUI_TRANSCRIPT_SCHEMA_VERSION):
        raise ValueError("unsupported retained transcript event/version")
    if "chat_id" in row and (not isinstance(row["chat_id"], str) or not row["chat_id"]):
        raise ValueError("invalid retained transcript chat identity")
    if "context_usage" in row and (
        row["context_usage"] != ContextUsageSnapshot.from_value(row["context_usage"]).to_dict()
    ):
        raise ValueError("invalid retained context usage")
    if event == "delegated_child":
        if (any(not isinstance(row.get(name), str) or not row.get(name)
                for name in ("child_id", "child_session_key", "profile", "state"))
                or type(row.get("runtime_generation", 0)) is not int
                or cast(int, row.get("runtime_generation", 0)) < 0):
            raise ValueError("invalid retained delegated-child activity")
        optional_strings = (
            "parent_session_key", "outcome", "parent_run_id", "child_run_id", "parent_store_identity",
            "parent_incarnation", "root_key", "root_store_identity",
            "root_incarnation", "child_store_identity", "child_incarnation",
            "pending_approval_id", "blocked_run_id", "result_disposition", "spawn_call_id",
            "model", "reasoning_effort",
        )
        if any(
            row.get(name) is not None and not isinstance(row.get(name), str)
            for name in optional_strings
        ):
            raise ValueError("invalid retained delegated-child activity")
        integer_fields = (
            "parent_generation", "root_generation", "child_generation",
            "run_sequence", "state_sequence", "control_epoch",
        )
        if any(
            row.get(name) is not None and type(row.get(name)) is not int
            for name in integer_fields
        ):
            raise ValueError("invalid retained delegated-child activity")
        if any(
            name in row and delegated_child_run_total(row[name]) is None
            for name in DELEGATED_CHILD_RUN_TOTAL_FIELDS
        ):
            raise ValueError("invalid retained delegated-child run totals")
        boolean_fields = ("holds_capacity", "can_stop", "owned_work")
        if any(
            row.get(name) is not None and type(row.get(name)) is not bool
            for name in boolean_fields
        ):
            raise ValueError("invalid retained delegated-child activity")
        task_label = row.get("task_label")
        if task_label is not None and (
            not isinstance(task_label, str) or len(task_label) > 160
        ):
            raise ValueError("invalid retained delegated-child task label")
        result_summary = row.get("result_summary")
        if result_summary is not None and (
            not isinstance(result_summary, str) or len(result_summary) > 1000
        ):
            raise ValueError("invalid retained delegated-child result summary")
        for name in ("task_label_truncated", "result_summary_truncated"):
            if name in row and type(row[name]) is not bool:
                raise ValueError("invalid retained delegated-child truncation flag")
    if event == "context_compaction" and (
        not isinstance(row.get("compaction_id"), str) or not row.get("compaction_id")
        or row.get("phase") not in {"started", "succeeded", "failed", "cancelled"}
    ):
        raise ValueError("invalid retained compaction activity")
    if event == "goal_state" and not isinstance(row.get("goal_state"), dict):
        raise ValueError("invalid retained goal state")
    if event == "goal_status" and not isinstance(row.get("status"), str):
        raise ValueError("invalid retained goal status")
    for name in ("text", "content"):
        if name in row and not isinstance(row[name], (str, list)):
            raise ValueError("invalid retained display text")
    if _TEXT_SOURCE_REF_KEY in row and (
        not isinstance(row[_TEXT_SOURCE_REF_KEY], str) or not row[_TEXT_SOURCE_REF_KEY]
    ):
        raise ValueError("invalid retained canonical text reference")
    if _PROMPT_PREVIEW_KEY in row and not isinstance(row[_PROMPT_PREVIEW_KEY], str):
        raise ValueError("invalid retained prompt preview")
    for name in ("tool_events", "edits"):
        if name in row and (not isinstance(row[name], list)
                            or any(not isinstance(item, dict) for item in cast(list[object], row[name]))):
            raise ValueError("invalid retained display records")


def validate_retained_webui_thread(data: dict[str, object]) -> None:
    """Qualify retained WebuiThreadPersistedPayload/UIMessage snapshots purely.

    Legacy JSON snapshots and current replay payloads share these display rows;
    accepting their outer messages list alone cannot certify retained evidence.
    Unknown fields fail closed so a future reference representation needs its
    owner's explicit inventory support before maintenance can delete anything.
    """
    allowed = {
        "schemaVersion", "schema_version", "sessionKey", "chat_id", "savedAt", "messages",
        "fork_boundary_message_count", "completed_turn_ids", "has_pending_tool_calls",
        "active_turn_id", "page", "workspace_scope", "workspace_access_request",
        "workspace_permissions",
    }
    if set(data) - allowed or not isinstance(data.get("messages"), list):
        raise ValueError("unsupported retained thread record")
    versions = [data[name] for name in ("schemaVersion", "schema_version") if name in data]
    if len(versions) > 1 or any(type(value) is not int or value != WEBUI_TRANSCRIPT_SCHEMA_VERSION for value in versions):
        raise ValueError("unsupported retained display version")
    for name in ("sessionKey", "chat_id", "savedAt"):
        if name in data and not isinstance(data[name], str):
            raise ValueError("invalid retained thread identity")
    for name in ("fork_boundary_message_count",):
        if name in data and (type(data[name]) is not int or cast(int, data[name]) < 0):
            raise ValueError("invalid retained thread count")
    if "completed_turn_ids" in data and (
        not isinstance(data["completed_turn_ids"], list)
        or any(not isinstance(value, str) for value in cast(list[object], data["completed_turn_ids"]))
    ):
        raise ValueError("invalid retained completed turns")
    if "has_pending_tool_calls" in data and type(data["has_pending_tool_calls"]) is not bool:
        raise ValueError("invalid retained pending state")
    if data.get("active_turn_id") is not None and not isinstance(data["active_turn_id"], str):
        raise ValueError("invalid retained active turn")
    for name in ("workspace_scope", "workspace_access_request", "workspace_permissions"):
        if name in data and data[name] is not None and not isinstance(data[name], dict):
            raise ValueError("invalid retained workspace projection")
    if "page" in data:
        page = data["page"]
        page_fields = {"before_cursor", "has_more_before", "loaded_message_count", "total_known_message_count", "user_message_offset", "first_turn_ordinal", "loaded_turn_count", "total_turn_count"}
        if not isinstance(page, dict) or set(cast(dict[object, object], page)) - page_fields:
            raise ValueError("invalid retained thread page")
        checked = cast(dict[str, object], page)
        for name, value in checked.items():
            if name == "before_cursor":
                valid = value is None or isinstance(value, str)
            elif name == "has_more_before":
                valid = type(value) is bool
            else:
                valid = type(value) is int and value >= 0
            if not valid:
                raise ValueError("invalid retained thread page")
        if (checked.get("has_more_before") is not False
                or checked.get("before_cursor") is not None
                or checked.get("user_message_offset", 0) != 0
                or any(checked[name] != len(cast(list[object], data["messages"]))
                       for name in ("loaded_message_count", "total_known_message_count") if name in checked)):
            raise ValueError("incomplete retained thread page")

    strings = {"id", "content", "activitySegmentId", "reasoning", "turnId", "promptId"}
    numbers = {"createdAt", "latencyMs", "completedAt", "contextWindowTokens", "turnSeq",
               "turnOrdinal"}
    booleans = {"isStreaming", "reasoningStreaming"}
    objects = {"compaction", "delegatedChild", "usage", "source", "sessionMessage", "contextUsage"}
    records = {"toolEvents", "fileEdits", "cliApps", "mcpPresets", "sessionMentions", "roundUsages"}
    choices = {
        "role": {"user", "assistant", "tool", "system"},
        "kind": {"message", "trace", "compaction", "delegated_child", "run_stopped"},
        "activityKind": {"model"}, "compactReply": {"empty", "failed"},
        "turnPhase": {"user", "reasoning", "activity", "answer", "complete"},
        "deliveryStatus": {"sending", "accepted", "failed"},
        "deliveryErrorKind": {
            "message_too_big", "workspace_scope_rejected", "connection_closed",
            "session_recovery_required", "turn_rejected",
        },
    }
    known = strings | numbers | booleans | objects | records | set(choices) | {"traces", "images", "media"}
    for raw in cast(list[object], data["messages"]):
        if not isinstance(raw, dict):
            raise ValueError("nonobject retained display message")
        row = cast(dict[str, object], raw)
        if set(row) - known or not {"id", "role", "content", "createdAt"} <= set(row):
            raise ValueError("unsupported retained display message")
        for name, value in row.items():
            if name in strings:
                valid = isinstance(value, str) and (name != "id" or bool(value))
            elif name in numbers:
                valid = type(value) in (int, float) and math.isfinite(cast(int | float, value)) and cast(int | float, value) >= 0
            elif name in booleans:
                valid = type(value) is bool
            elif name in choices:
                valid = isinstance(value, str) and value in choices[name]
            elif name == "contextUsage":
                if not isinstance(value, dict):
                    raise ValueError("invalid retained context usage")
                snapshot = cast(dict[str, object], value)
                normalized = ContextUsageSnapshot.from_value({
                    "context_tokens": snapshot.get("contextTokens"),
                    "context_window_tokens": snapshot.get("contextWindowTokens"),
                })
                valid = (
                    {"contextTokens", "contextWindowTokens"} <= snapshot.keys()
                    and not snapshot.keys() - {"contextTokens", "contextWindowTokens", "completionTurnSeq"}
                    and snapshot["contextTokens"] == normalized.context_tokens
                    and snapshot["contextWindowTokens"] == normalized.context_window_tokens
                    and ("completionTurnSeq" not in snapshot
                         or (type(snapshot["completionTurnSeq"]) is int
                             and snapshot["completionTurnSeq"] >= 0))
                )
            elif name in objects:
                valid = isinstance(value, dict)
            elif name in records:
                # Replay can retain a null toolEvents field after merging an
                # ordinary trace with a prior unstructured activity row.
                valid = (name == "toolEvents" and value is None) or (
                    isinstance(value, list) and all(isinstance(item, dict) for item in cast(list[object], value)))
            elif name == "traces":
                valid = isinstance(value, list) and all(isinstance(item, str) for item in cast(list[object], value))
            else:
                valid = isinstance(value, list)
                if valid:
                    for media in cast(list[object], value):
                        if not isinstance(media, dict):
                            valid = False
                            break
                        item = cast(dict[str, object], media)
                        fields = {"url", "name", "kind", "id"}
                        if name == "images":
                            fields.add("path")
                        if (set(item) - fields or any(not isinstance(field, str) for field in item.values())
                                or (name == "media" and item.get("kind") not in {"image", "video", "file"})):
                            valid = False
                            break
            if not valid:
                raise ValueError("invalid retained display message field")


def media_publication(value: object) -> AbstractContextManager[None]:
    from kohaku.attachments._media import configured_custody
    from kohaku.attachments.store import AttachmentStore

    custody = configured_custody()
    custody.declare("webui", get_webui_dir().resolve(strict=True))
    return AttachmentStore(custody.root / "attachments", media_root=custody.root).publication(value)


def _fsync_transcript_directory(path: Path) -> None:
    from kohaku.attachments._media import fsync_directory

    fsync_directory(path)


def _read_transcript_file(path: Path) -> list[dict[str, Any]]:
    lines_out: list[dict[str, Any]] = []
    try:
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("bad jsonl at {} line {}", path, line_no)
                    continue
                if isinstance(obj, dict):
                    lines_out.append(cast(dict[str, Any], obj))
    except OSError as e:
        logger.warning("read transcript failed {}: {}", path, e)
        return []
    return lines_out


def _records_bytes(records: list[dict[str, Any]]) -> int:
    total = 0
    for record in records:
        total += len(_record_json_line(record).encode("utf-8")) + 1
    return total


def _flatten_turns(turns: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    return [record for turn in turns for record in turn]


def _records_with_replay_identity(
    records: list[dict[str, Any]],
    *,
    turn_ordinal: int,
) -> list[dict[str, Any]]:
    return [
        {
            **record,
            _WEBUI_REPLAY_IDENTITY_KEY: f"turn:{turn_ordinal}:record:{record_index}",
        }
        for record_index, record in enumerate(records)
    ]


def _write_records_to_path(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with media_publication(rows):
            with open(tmp_path, "w", encoding="utf-8") as f:
                for row in rows:
                    raw = _record_json_line(row)
                    if len(raw.encode("utf-8")) > _MAX_TRANSCRIPT_FILE_BYTES:
                        raise ValueError("webui transcript line too large")
                    f.write(raw + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
            _fsync_transcript_directory(path.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _segment_file_path(session_key: str, segment_id: str) -> Path:
    return webui_transcript_segments_dir(session_key) / f"{segment_id}.jsonl"


def _segment_ids_on_disk(session_key: str) -> list[str]:
    directory = webui_transcript_segments_dir(session_key)
    if not directory.is_dir():
        return []
    return sorted(
        path.stem
        for path in directory.iterdir()
        if path.is_file() and _TRANSCRIPT_SEGMENT_RE.fullmatch(path.name)
    )


def _segment_manifest_entry(session_key: str, segment_id: str) -> dict[str, Any]:
    path = _segment_file_path(session_key, segment_id)
    lines = _read_transcript_file(path)
    return {
        "id": segment_id,
        "bytes": path.stat().st_size if path.exists() else 0,
        "turn_count": len(_split_transcript_turns(lines)),
        "user_count": sum(1 for line in lines if _is_user_transcript_row(line)),
    }


def _non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _normalize_manifest_entry(session_key: str, entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    manifest_entry = cast(dict[str, Any], entry)
    segment_id = manifest_entry.get("id")
    if not isinstance(segment_id, str) or not _TRANSCRIPT_SEGMENT_RE.fullmatch(f"{segment_id}.jsonl"):
        return None
    segment_path = _segment_file_path(session_key, segment_id)
    values = {
        key: _non_negative_int(manifest_entry.get(key))
        for key in ("bytes", "turn_count", "user_count")
    }
    if not segment_path.is_file() or values["bytes"] != segment_path.stat().st_size:
        return None
    if values["turn_count"] is None or values["user_count"] is None:
        return None
    return {
        "id": segment_id,
        "bytes": values["bytes"],
        "turn_count": values["turn_count"],
        "user_count": values["user_count"],
    }


def _write_segment_manifest(
    session_key: str,
    entries: list[dict[str, Any]],
    *,
    active_name: str | None = None,
) -> None:
    directory = webui_transcript_segments_dir(session_key)
    directory.mkdir(parents=True, exist_ok=True)
    data = {
        "version": _TRANSCRIPT_SEGMENT_MANIFEST_VERSION,
        "segments": entries,
        "active": active_name,
    }
    path = _webui_transcript_manifest_path(session_key)
    tmp_path = path.with_suffix(".json.tmp")
    try:
        from kohaku.attachments._inventory import rows
        from kohaku.attachments._media import read_bytes

        retained_rows: list[dict[str, object]] = []
        for entry in entries:
            retained_rows.extend(rows(read_bytes(directory / f"{entry['id']}.jsonl")))
        if active_name:
            retained_rows.extend(rows(read_bytes(get_webui_dir() / active_name)))
        with media_publication(retained_rows):
            with tmp_path.open("w", encoding="utf-8") as handle:
                handle.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
            _fsync_transcript_directory(directory)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _transcript_file_name(value: object) -> str | None:
    if not isinstance(value, str) or not value or not value.endswith(".jsonl"):
        return None
    if "/" in value or "\\" in value or value != Path(value).name:
        return None
    return value


def _transcript_rotation_intent_path(session_key: str) -> Path:
    return webui_transcript_segments_dir(session_key) / _TRANSCRIPT_ROTATION_INTENT_NAME


class _TranscriptRotationIntent(NamedTuple):
    source_active: str | None
    target_active: str | None
    committed_segments: frozenset[str]


def _write_transcript_rotation_intent(
    session_key: str,
    *,
    source_active: str,
    target_active: str,
    committed_segments: Sequence[str],
) -> None:
    """Record a rotation before any segment is published.

    The intent is a committed watermark: it names the active file the rotation
    started from and the segments that were committed at that point. A crash
    before the manifest commit therefore leaves the source active authoritative
    and the published segments uncommitted.
    """
    directory = webui_transcript_segments_dir(session_key)
    directory.mkdir(parents=True, exist_ok=True)
    _write_manifest_json(
        _transcript_rotation_intent_path(session_key),
        {
            "version": _TRANSCRIPT_ROTATION_INTENT_VERSION,
            "source_active": source_active,
            "target_active": target_active,
            "committed_segments": list(committed_segments),
        },
    )
    _fsync_transcript_directory(directory)


def _read_transcript_rotation_intent(
    session_key: str,
) -> _TranscriptRotationIntent | None:
    path = _transcript_rotation_intent_path(session_key)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    intent = cast(dict[str, Any], data)
    raw_segments = intent.get("committed_segments")
    if (
        intent.get("version") != _TRANSCRIPT_ROTATION_INTENT_VERSION
        or not isinstance(raw_segments, list)
    ):
        return None
    committed: set[str] = set()
    for raw_segment in cast(list[Any], raw_segments):
        if not isinstance(raw_segment, str) or not _TRANSCRIPT_SEGMENT_RE.fullmatch(
            f"{raw_segment}.jsonl"
        ):
            return None
        committed.add(raw_segment)
    return _TranscriptRotationIntent(
        _transcript_file_name(intent.get("source_active")),
        _transcript_file_name(intent.get("target_active")),
        frozenset(committed),
    )


def _committed_manifest_active(session_key: str) -> str | None:
    path = _webui_transcript_manifest_path(session_key)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    manifest = cast(dict[str, Any], data)
    if manifest.get("version") != _TRANSCRIPT_SEGMENT_MANIFEST_VERSION:
        return None
    return _transcript_file_name(manifest.get("active"))


def _recover_interrupted_rotation(session_key: str) -> None:
    """Roll back or finish a rotation that stopped before its manifest commit."""
    intent = _read_transcript_rotation_intent(session_key)
    if intent is None:
        return
    root = get_webui_dir()
    if intent.target_active is not None and (
        _committed_manifest_active(session_key) == intent.target_active
    ):
        # The manifest commit succeeded; only the old active unlink is left.
        if intent.source_active is not None and intent.source_active != intent.target_active:
            with suppress(OSError):
                (root / intent.source_active).unlink()
    else:
        # No manifest commit: the source active still holds every turn. Drop the
        # uncommitted segments and the uncommitted tail so the read path never
        # sees both generations.
        if intent.target_active is not None:
            with suppress(OSError):
                (root / intent.target_active).unlink()
        for segment_id in _segment_ids_on_disk(session_key):
            if segment_id not in intent.committed_segments:
                with suppress(OSError):
                    _segment_file_path(session_key, segment_id).unlink()
    with suppress(OSError):
        _transcript_rotation_intent_path(session_key).unlink()


def _rebuild_segment_manifest(
    session_key: str,
) -> tuple[list[dict[str, Any]], str | None]:
    segment_ids = _segment_ids_on_disk(session_key)
    entries = [_segment_manifest_entry(session_key, segment_id) for segment_id in segment_ids]
    stem = _transcript_stem(session_key)
    active_names = sorted(
        path.name
        for path in get_webui_dir().glob(f"{stem}.active.*.jsonl")
        if path.is_file()
    )
    # Never merge two active generations. One committed file is recoverable;
    # multiple candidates need operator review.
    active_name = active_names[0] if len(active_names) == 1 else None
    if entries or active_name:
        _write_segment_manifest(session_key, entries, active_name=active_name)
    else:
        _webui_transcript_manifest_path(session_key).unlink(missing_ok=True)
    return entries, active_name


def _read_segment_manifest_state(
    session_key: str,
    *,
    recover_rotation: bool = True,
) -> tuple[list[dict[str, Any]], str | None]:
    _migrate_legacy_transcript(session_key)
    directory = webui_transcript_segments_dir(session_key)
    if not directory.is_dir():
        return [], None
    if recover_rotation:
        _recover_interrupted_rotation(session_key)
    path = _webui_transcript_manifest_path(session_key)
    if not path.is_file():
        return _rebuild_segment_manifest(session_key)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        manifest = cast(dict[str, Any], data) if isinstance(data, dict) else None
        raw_segments = manifest.get("segments") if manifest is not None else None
        if (
            manifest is None
            or manifest.get("version") not in (
                _LEGACY_TRANSCRIPT_SEGMENT_MANIFEST_VERSION,
                _TRANSCRIPT_SEGMENT_MANIFEST_VERSION,
            )
            or not isinstance(raw_segments, list)
        ):
            return _rebuild_segment_manifest(session_key)
        entries: list[dict[str, Any]] = []
        for entry in cast(list[Any], raw_segments):
            normalized = _normalize_manifest_entry(session_key, entry)
            if normalized is None:
                return _rebuild_segment_manifest(session_key)
            entries.append(normalized)
        if manifest.get("version") == _LEGACY_TRANSCRIPT_SEGMENT_MANIFEST_VERSION:
            # Version 2 uses the original active filename. The next rotation
            # writes a version 3 manifest with the committed active filename.
            return entries, None
        active_name = manifest.get("active")
        if active_name is not None and (
            not isinstance(active_name, str)
            or "/" in active_name
            or "\\" in active_name
            or not active_name.endswith(".jsonl")
        ):
            return _rebuild_segment_manifest(session_key)
        return entries, active_name
    except (OSError, json.JSONDecodeError, TypeError, AttributeError):
        return _rebuild_segment_manifest(session_key)


def _read_segment_manifest_entries(
    session_key: str,
    *,
    recover_rotation: bool = True,
) -> list[dict[str, Any]]:
    return _read_segment_manifest_state(session_key, recover_rotation=recover_rotation)[0]


def _read_segment_ids(session_key: str) -> list[str]:
    return [entry["id"] for entry in _read_segment_manifest_entries(session_key)]


def _append_segment_turns(
    session_key: str,
    turns: list[list[dict[str, Any]]],
    *,
    write_manifest: bool = True,
    recover_rotation: bool = True,
) -> list[dict[str, Any]]:
    if not turns:
        return _read_segment_manifest_entries(session_key, recover_rotation=recover_rotation)
    entries = _read_segment_manifest_entries(session_key, recover_rotation=recover_rotation)
    next_id = int(entries[-1]["id"]) + 1 if entries else 1
    batch: list[list[dict[str, Any]]] = []
    batch_bytes = 0

    def write_batch() -> None:
        nonlocal next_id
        segment_id = f"{next_id:06d}"
        path = _segment_file_path(session_key, segment_id)
        _write_records_to_path(path, _flatten_turns(batch))
        entries.append({
            "id": segment_id,
            "bytes": path.stat().st_size,
            "turn_count": len(batch),
            "user_count": sum(
                1
                for turn in batch
                for row in turn
                if _is_user_transcript_row(row)
            ),
        })
        next_id += 1

    for turn in turns:
        turn_bytes = _records_bytes(turn)
        if batch and batch_bytes + turn_bytes > _MAX_TRANSCRIPT_FILE_BYTES:
            write_batch()
            batch = []
            batch_bytes = 0
        batch.append(turn)
        batch_bytes += turn_bytes
    if batch:
        write_batch()
    if write_manifest:
        _write_segment_manifest(session_key, entries)
    return entries


def _rotate_active_transcript_if_needed(session_key: str) -> None:
    active_path = active_transcript_path(session_key)
    if not active_path.is_file():
        return
    try:
        if active_path.stat().st_size <= _ACTIVE_TRANSCRIPT_ROTATE_BYTES:
            return
    except OSError:
        return

    lines = _read_transcript_file(active_path)
    if not lines:
        return
    turns = _split_transcript_turns(lines)
    if len(turns) <= 1:
        return

    keep_start = len(turns) - 1
    keep_bytes = 0
    for idx in range(len(turns) - 1, -1, -1):
        turn_bytes = _records_bytes(turns[idx])
        if idx == len(turns) - 1 or keep_bytes + turn_bytes <= _TARGET_ACTIVE_TRANSCRIPT_BYTES:
            keep_start = idx
            keep_bytes += turn_bytes
            continue
        break

    moved = turns[:keep_start]
    kept = turns[keep_start:]
    if not moved:
        return
    committed_entries = _read_segment_manifest_entries(session_key)
    active_name = f"{_transcript_stem(session_key)}.active.{secrets.token_hex(8)}.jsonl"
    # Publish the intent first. A crash before the manifest commit leaves no
    # committed rotation, so recovery keeps this active file and drops the
    # uncommitted segments instead of reading both generations.
    _write_transcript_rotation_intent(
        session_key,
        source_active=active_path.name,
        target_active=active_name,
        committed_segments=[str(entry["id"]) for entry in committed_entries],
    )
    entries = _append_segment_turns(
        session_key,
        moved,
        write_manifest=False,
        recover_rotation=False,
    )
    next_active = get_webui_dir() / active_name
    _write_records_to_path(next_active, _flatten_turns(kept))
    # The manifest commit is the rotation point. Before it, readers use the
    # old active file. After it, readers use the segments plus the new active.
    _write_segment_manifest(session_key, entries, active_name=active_name)
    with suppress(OSError):
        _transcript_rotation_intent_path(session_key).unlink()
    _fsync_transcript_directory(webui_transcript_segments_dir(session_key))
    with suppress(OSError):
        active_path.unlink()
    new_segment_ids = [str(entry["id"]) for entry in entries[len(committed_entries):]]
    try:
        from kohaku.webui.transcript_index import on_transcript_rotated

        on_transcript_rotated(
            session_key,
            new_segment_ids=new_segment_ids,
            next_active_path=next_active,
        )
    except OSError as exc:
        logger.debug("transcript index rotation update skipped for {}: {}", session_key, exc)


def _chunk_ids(session_key: str) -> list[str]:
    _rotate_active_transcript_if_needed(session_key)
    ids = _read_segment_ids(session_key)
    if active_transcript_path(session_key).is_file():
        ids.append(_TRANSCRIPT_ACTIVE_CHUNK_ID)
    return ids


def _read_chunk_turns(session_key: str, chunk_id: str) -> list[list[dict[str, Any]]]:
    if chunk_id == _TRANSCRIPT_ACTIVE_CHUNK_ID:
        path = active_transcript_path(session_key)
    else:
        path = _segment_file_path(session_key, chunk_id)
    if not path.is_file():
        return []
    return _split_transcript_turns(_read_transcript_file(path))


def _cached_chunk_turns(
    session_key: str,
    chunk_id: str,
    turn_cache: dict[str, list[list[dict[str, Any]]]],
) -> list[list[dict[str, Any]]]:
    if chunk_id not in turn_cache:
        turn_cache[chunk_id] = _read_chunk_turns(session_key, chunk_id)
    return turn_cache[chunk_id]


def _encode_page_cursor(before_turn_ordinal: int) -> str:
    raw = json.dumps(
        {"before_turn": before_turn_ordinal},
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_page_cursor(value: str | None) -> int | None:
    if not value:
        return None
    try:
        padded = value + "=" * (-len(value) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except (binascii.Error, json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    cursor_data = cast(dict[str, Any], data)
    before_turn = cursor_data.get("before_turn")
    if (
        isinstance(before_turn, bool)
        or not isinstance(before_turn, int)
        or before_turn < 0
    ):
        return None
    return before_turn


def _encode_after_cursor(after_turn_ordinal: int) -> str:
    raw = json.dumps(
        {"after_turn": after_turn_ordinal},
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_after_cursor(value: str | None) -> int | None:
    if not value:
        return None
    try:
        padded = value + "=" * (-len(value) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
    except (binascii.Error, json.JSONDecodeError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    cursor_data = cast(dict[str, Any], data)
    after_turn = cursor_data.get("after_turn")
    if (
        isinstance(after_turn, bool)
        or not isinstance(after_turn, int)
        or after_turn < 0
    ):
        return None
    return after_turn


def _coerce_page_limit(limit: int | None) -> int:
    if limit is None:
        return _DEFAULT_TRANSCRIPT_PAGE_LIMIT
    return max(1, min(_MAX_TRANSCRIPT_PAGE_LIMIT, int(limit)))


def _chunk_turn_refs(
    session_key: str,
    turn_cache: dict[str, list[list[dict[str, Any]]]],
) -> list[_TranscriptChunkRef]:
    refs: list[_TranscriptChunkRef] = []
    ordinal = 0
    for entry in _read_segment_manifest_entries(session_key):
        chunk_id = str(entry["id"])
        turn_count = int(entry["turn_count"])
        if turn_count <= 0:
            continue
        refs.append(_TranscriptChunkRef(chunk_id, ordinal, turn_count, int(entry["user_count"])))
        ordinal += turn_count
    # Use the same structural boundaries as segment rotation and replay.
    # Cache the decoded active chunk for just this request, not across writes.
    active_turns = _cached_chunk_turns(session_key, _TRANSCRIPT_ACTIVE_CHUNK_ID, turn_cache)
    if active_turns:
        refs.append(_TranscriptChunkRef(
            _TRANSCRIPT_ACTIVE_CHUNK_ID,
            ordinal,
            len(active_turns),
            sum(1 for turn in active_turns for row in turn if _is_user_transcript_row(row)),
        ))
    return refs


def _count_user_messages_before_ordinal(
    session_key: str,
    chunks: list[_TranscriptChunkRef],
    before_ordinal: int,
    turn_cache: dict[str, list[list[dict[str, Any]]]],
) -> int:
    total = 0
    for chunk in chunks:
        if before_ordinal <= chunk.start_ordinal:
            break
        local_end = min(chunk.turn_count, before_ordinal - chunk.start_ordinal)
        if local_end <= 0:
            continue
        if local_end >= chunk.turn_count:
            total += chunk.user_count
            continue
        turns = _cached_chunk_turns(session_key, chunk.chunk_id, turn_cache)
        total += sum(
            1
            for turn in turns[:local_end]
            for row in turn
            if _is_user_transcript_row(row)
        )
    return total


def _select_transcript_page(
    session_key: str,
    *,
    limit: int | None,
    before: str | None,
    _manifest_rebuilt: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    page_limit = _coerce_page_limit(limit)
    turn_cache: dict[str, list[list[dict[str, Any]]]] = {}
    chunks = _chunk_turn_refs(session_key, turn_cache)
    total_turns = sum(chunk.turn_count for chunk in chunks)
    before_ordinal = _decode_page_cursor(before)
    upper_ordinal = total_turns if before_ordinal is None else min(before_ordinal, total_turns)
    selected: list[_TranscriptTurnRef] = []
    selected_message_count = 0

    for chunk in reversed(chunks):
        if chunk.start_ordinal >= upper_ordinal:
            continue
        local_upper = min(chunk.turn_count, upper_ordinal - chunk.start_ordinal)
        if local_upper <= 0:
            continue
        turns = _cached_chunk_turns(session_key, chunk.chunk_id, turn_cache)
        if (
            chunk.chunk_id != _TRANSCRIPT_ACTIVE_CHUNK_ID
            and len(turns) != chunk.turn_count
            and not _manifest_rebuilt
        ):
            _rebuild_segment_manifest(session_key)
            return _select_transcript_page(
                session_key,
                limit=limit,
                before=before,
                _manifest_rebuilt=True,
            )
        local_upper = min(local_upper, len(turns))
        for turn_index in range(local_upper - 1, -1, -1):
            ordinal = chunk.start_ordinal + turn_index
            turn = turns[turn_index]
            selected.append(_TranscriptTurnRef(ordinal, turn))
            selected_message_count += len(replay_transcript_to_ui_messages(turn))
            if selected_message_count >= page_limit:
                break
        if selected_message_count >= page_limit:
            break

    selected_chronological = list(reversed(selected))
    lines = [
        record
        for ref in selected_chronological
        for record in _records_with_replay_identity(
            ref.records,
            turn_ordinal=ref.ordinal,
        )
    ]
    if not selected_chronological:
        return [], {
            "before_cursor": None,
            "has_more_before": False,
            "loaded_message_count": 0,
            "user_message_offset": 0,
        }

    first_ref = selected_chronological[0]
    last_ref = selected_chronological[-1]
    has_more = first_ref.ordinal > 0
    has_more_after = last_ref.ordinal + 1 < total_turns
    page = {
        "before_cursor": _encode_page_cursor(first_ref.ordinal) if has_more else None,
        "has_more_before": has_more,
        "after_cursor": _encode_after_cursor(last_ref.ordinal + 1) if has_more_after else None,
        "has_more_after": has_more_after,
        "loaded_message_count": 0,
        # Turn bookkeeping for a whole-session navigator. All three come from
        # the chunk refs already computed above, so they cost nothing extra and
        # need no replay of history.
        "first_turn_ordinal": first_ref.ordinal,
        "loaded_turn_count": len(selected_chronological),
        "total_turn_count": total_turns,
        "user_message_offset": _count_user_messages_before_ordinal(
            session_key,
            chunks,
            first_ref.ordinal,
            turn_cache,
        ),
    }
    return lines, page


def _select_legacy_after_page(
    session_key: str,
    *,
    limit: int | None,
    after: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    page_limit = _coerce_page_limit(limit)
    after_ordinal = _decode_after_cursor(after)
    if after_ordinal is None:
        raise HistoryWindowError(409, "stale_history_cursor")
    turn_cache: dict[str, list[list[dict[str, Any]]]] = {}
    chunks = _chunk_turn_refs(session_key, turn_cache)
    total_turns = sum(chunk.turn_count for chunk in chunks)
    selected: list[_TranscriptTurnRef] = []
    selected_message_count = 0

    for chunk in chunks:
        if chunk.start_ordinal + chunk.turn_count <= after_ordinal:
            continue
        turns = _cached_chunk_turns(session_key, chunk.chunk_id, turn_cache)
        local_start = max(0, after_ordinal - chunk.start_ordinal)
        for turn_index in range(local_start, len(turns)):
            ordinal = chunk.start_ordinal + turn_index
            turn = turns[turn_index]
            selected.append(_TranscriptTurnRef(ordinal, turn))
            selected_message_count += len(replay_transcript_to_ui_messages(turn))
            if selected_message_count >= page_limit:
                break
        if selected_message_count >= page_limit:
            break

    if not selected:
        return [], {
            "before_cursor": _encode_page_cursor(total_turns) if total_turns > 0 else None,
            "has_more_before": total_turns > 0,
            "after_cursor": None,
            "has_more_after": False,
            "loaded_message_count": 0,
            "user_message_offset": _count_user_messages_before_ordinal(
                session_key, chunks, total_turns, turn_cache,
            ),
        }

    lines = [
        record
        for ref in selected
        for record in _records_with_replay_identity(ref.records, turn_ordinal=ref.ordinal)
    ]
    first_ref = selected[0]
    last_ref = selected[-1]
    has_more_before = first_ref.ordinal > 0
    has_more_after = last_ref.ordinal + 1 < total_turns
    return lines, {
        "before_cursor": _encode_page_cursor(first_ref.ordinal) if has_more_before else None,
        "has_more_before": has_more_before,
        "after_cursor": _encode_after_cursor(last_ref.ordinal + 1) if has_more_after else None,
        "has_more_after": has_more_after,
        "loaded_message_count": 0,
        "first_turn_ordinal": first_ref.ordinal,
        "loaded_turn_count": len(selected),
        "total_turn_count": total_turns,
        "user_message_offset": _count_user_messages_before_ordinal(
            session_key, chunks, first_ref.ordinal, turn_cache,
        ),
    }


def _select_legacy_around_page(
    session_key: str,
    *,
    limit: int | None,
    prompt_id: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not prompt_id:
        raise HistoryWindowError(404, "prompt_not_found")
    page_limit = _coerce_page_limit(limit)
    turn_cache: dict[str, list[list[dict[str, Any]]]] = {}
    chunks = _chunk_turn_refs(session_key, turn_cache)
    total_turns = sum(chunk.turn_count for chunk in chunks)
    all_turns: list[_TranscriptTurnRef] = []
    target_idx: int | None = None
    resolved_prompt_id = prompt_id

    for chunk in chunks:
        turns = _cached_chunk_turns(session_key, chunk.chunk_id, turn_cache)
        for local_idx, turn in enumerate(turns):
            ordinal = chunk.start_ordinal + local_idx
            ref = _TranscriptTurnRef(ordinal, turn)
            all_turns.append(ref)
            if target_idx is not None:
                continue
            for record_index, rec in enumerate(turn):
                if not _is_user_transcript_row(rec):
                    continue
                committed = rec.get(_PROMPT_SOURCE_EVENT)
                legacy_id = f"legacy:{ordinal}:{record_index}"
                if committed == prompt_id or legacy_id == prompt_id:
                    target_idx = len(all_turns) - 1
                    resolved_prompt_id = committed if isinstance(committed, str) and committed else legacy_id
                    break
            if target_idx is None:
                stamped = _records_with_replay_identity(turn, turn_ordinal=ordinal)
                replayed = replay_transcript_to_ui_messages(stamped)
                for msg in replayed:
                    if msg.get("role") == "user" and (
                        msg.get("id") == prompt_id or msg.get("promptId") == prompt_id
                    ):
                        target_idx = len(all_turns) - 1
                        pid = msg.get("promptId") or msg.get("id")
                        if isinstance(pid, str) and pid:
                            resolved_prompt_id = pid
                        break

    if target_idx is None:
        raise HistoryWindowError(404, "prompt_not_found")

    target_ref = all_turns[target_idx]
    target_msg_count = max(1, len(replay_transcript_to_ui_messages(target_ref.records)))
    half_before = max(1, (page_limit - target_msg_count) // 2)
    half_after = max(1, page_limit - target_msg_count - half_before)

    before_refs: list[_TranscriptTurnRef] = []
    budget = 0
    for idx in range(target_idx - 1, -1, -1):
        ref = all_turns[idx]
        before_refs.append(ref)
        budget += len(replay_transcript_to_ui_messages(ref.records))
        if budget >= half_before:
            break
    before_refs.reverse()

    after_refs: list[_TranscriptTurnRef] = []
    budget = 0
    for idx in range(target_idx + 1, len(all_turns)):
        ref = all_turns[idx]
        after_refs.append(ref)
        budget += len(replay_transcript_to_ui_messages(ref.records))
        if budget >= half_after:
            break

    selected = [*before_refs, target_ref, *after_refs]
    lines = [
        record
        for ref in selected
        for record in _records_with_replay_identity(ref.records, turn_ordinal=ref.ordinal)
    ]
    first_ref = selected[0]
    last_ref = selected[-1]
    has_more_before = first_ref.ordinal > 0
    has_more_after = last_ref.ordinal + 1 < total_turns
    return lines, {
        "before_cursor": _encode_page_cursor(first_ref.ordinal) if has_more_before else None,
        "has_more_before": has_more_before,
        "after_cursor": _encode_after_cursor(last_ref.ordinal + 1) if has_more_after else None,
        "has_more_after": has_more_after,
        "target_prompt_id": resolved_prompt_id,
        "loaded_message_count": 0,
        "first_turn_ordinal": first_ref.ordinal,
        "loaded_turn_count": len(selected),
        "total_turn_count": total_turns,
        "user_message_offset": _count_user_messages_before_ordinal(
            session_key, chunks, first_ref.ordinal, turn_cache,
        ),
    }


_TURN_INDEX_DEFAULT_LIMIT = 400


def _prompt_preview_text(raw: str) -> str:
    compact = " ".join(raw.split())
    return compact if len(compact) <= 120 else f"{compact[:117]}..."


def _canonical_event_text(event: Mapping[str, Any]) -> str | None:
    content = event.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in cast(list[object], content):
            if isinstance(item, dict):
                item_dict = cast(dict[str, Any], item)
                if item_dict.get("type") == "text":
                    part = item_dict.get("text")
                    if isinstance(part, str):
                        parts.append(part)
        return "".join(parts)
    return None


def hydrate_consolidated_transcript_lines(
    lines: list[dict[str, Any]],
    canonical_events_loader: Callable[[Sequence[str]], Mapping[str, Mapping[str, Any]]] | None,
) -> list[dict[str, Any]]:
    """Resolve ``_webui_text_ref`` rows from canonical events via bounded lookup."""
    if not lines or canonical_events_loader is None:
        return lines
    needed: list[str] = []
    for rec in lines:
        if rec.get("text") is not None:
            continue
        ref = rec.get(_TEXT_SOURCE_REF_KEY)
        if isinstance(ref, str) and ref:
            needed.append(ref)
    if not needed:
        return lines
    resolved = canonical_events_loader(list(dict.fromkeys(needed)))
    if not resolved:
        return lines
    hydrated: list[dict[str, Any]] = []
    for rec in lines:
        if rec.get("text") is None:
            ref = rec.get(_TEXT_SOURCE_REF_KEY)
            if isinstance(ref, str) and ref in resolved:
                text = _canonical_event_text(resolved[ref])
                if text is not None:
                    copy = dict(rec)
                    copy["text"] = text
                    hydrated.append(copy)
                    continue
        hydrated.append(rec)
    return hydrated


def _turn_label(record: dict[str, Any] | None, ordinal: int) -> str:
    text = ""
    if record is not None:
        raw = record.get("text")
        if not isinstance(raw, str):
            raw = record.get(_PROMPT_PREVIEW_KEY)
        if not isinstance(raw, str):
            raw = record.get("content")
        if isinstance(raw, str):
            text = " ".join(raw.split())
    if not text:
        return f"Prompt {ordinal + 1}"
    return text if len(text) <= 120 else f"{text[:117]}..."


class HistoryWindowError(RuntimeError):
    """Explicit client-visible failure for a stale cursor or missing target."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


_LEGACY_ADOPTION_CACHE: dict[tuple[Any, ...], bool] = {}
_LEGACY_ADOPTION_CACHE_MAX = 256


def _legacy_display_rows_adoptable(
    session_key: str, expected_source: SourceState | None,
) -> bool:
    """Whether a generation-0 display history starts with pre-stamping rows.

    Sessions created before display rows were origin-stamped keep their whole
    history unbound. Rows written after the upgrade (``/model`` replies, new
    turns) are stamped with the current origin. The origin-bound index would
    expose only the stamped suffix and hide the real history, so such a
    history is served by the legacy reader instead. This is fail-closed:
    any row stamped with a *different* origin (a prior deleted/reset
    lifetime), or a first row that is already stamped, keeps the strict
    origin-bound path. Scanning is read-only and cached per file signature.
    """
    if expected_source is None or expected_source.generation != 0:
        return False
    origin = _record_origin(expected_source)
    paths = [_segment_file_path(session_key, seg) for seg in _read_segment_ids(session_key)]
    paths.append(active_transcript_path(session_key))
    signature: list[tuple[str, int, int, int]] = []
    existing: list[Path] = []
    for path in paths:
        try:
            info = path.stat()
        except OSError:
            continue
        signature.append((str(path), info.st_ino, info.st_size, info.st_mtime_ns))
        existing.append(path)
    if not existing:
        return False
    cache_key = (origin, tuple(signature))
    cached = _LEGACY_ADOPTION_CACHE.get(cache_key)
    if cached is not None:
        return cached
    marker = _RECORD_ORIGIN.encode("ascii")
    origin_bytes = origin.encode("ascii")
    saw_unbound = False
    saw_row = False
    result: bool | None = None
    try:
        for path in existing:
            with path.open("rb") as handle:
                for raw in handle:
                    if not raw.strip():
                        continue
                    stamped = marker in raw
                    if not saw_row:
                        saw_row = True
                        if stamped:
                            result = False
                            break
                    if not stamped:
                        saw_unbound = True
                    elif origin_bytes not in raw:
                        result = False
                        break
            if result is not None:
                break
    except OSError:
        return False
    if result is None:
        result = saw_unbound
    if len(_LEGACY_ADOPTION_CACHE) >= _LEGACY_ADOPTION_CACHE_MAX:
        _LEGACY_ADOPTION_CACHE.clear()
    _LEGACY_ADOPTION_CACHE[cache_key] = result
    return result


def session_turn_index(
    session_key: str,
    *,
    limit: int | None = None,
    before: str | None = None,
    expected_source: SourceState | None = None,
) -> dict[str, Any] | None:
    """Summarise a page of turns and visible prompts without replaying display rows."""
    page_limit = max(
        1,
        min(_MAX_TRANSCRIPT_PAGE_LIMIT, int(limit) if limit is not None else _TURN_INDEX_DEFAULT_LIMIT),
    )
    legacy_adoptable = _legacy_display_rows_adoptable(session_key, expected_source)
    if expected_source is not None and not legacy_adoptable:
        from kohaku.webui.transcript_index import (
            encode_window_cursor,
            read_prompt_summary_range,
        )

        summary = read_prompt_summary_range(
            session_key,
            expected_source=expected_source,
            limit=page_limit,
            before=before,
        )
        if summary.status == "stale_cursor":
            raise HistoryWindowError(409, "stale_history_cursor")
        if summary.status == "unavailable":
            raise HistoryWindowError(503, "history_index_unavailable")
        if summary.status == "ok" and summary.entries:
            prompts_payload: list[dict[str, Any]] = []
            turns_by_ordinal: dict[int, dict[str, Any]] = {}
            for item in summary.entries:
                prompts_payload.append({
                    "prompt_id": item.prompt_id,
                    "turn_ordinal": item.turn_ordinal,
                    "prompt_ordinal": item.prompt_ordinal,
                    "label": item.label,
                    "created_at": item.created_at_ms,
                    "locator": item.locator,
                })
                if item.turn_ordinal not in turns_by_ordinal:
                    turns_by_ordinal[item.turn_ordinal] = {
                        "ordinal": item.turn_ordinal,
                        "label": item.label,
                        "created_at": item.created_at_ms,
                        "cursor": encode_window_cursor(
                            origin=summary.origin, ordinal=item.turn_ordinal + 1,
                        ),
                        "prompt_id": item.prompt_id,
                        "locator": item.locator,
                    }
            turns_list = [turns_by_ordinal[key] for key in sorted(turns_by_ordinal)]
            return {
                "schemaVersion": WEBUI_TRANSCRIPT_SCHEMA_VERSION,
                "sessionKey": session_key,
                "turns": turns_list,
                "prompts": prompts_payload,
                "total_turn_count": summary.total_turn_count or 0,
                "total_prompt_count": summary.total_prompt_count or 0,
                "page": {
                    "before_cursor": summary.before_cursor,
                    "has_more_before": summary.has_more_before,
                    "loaded_turn_count": len(turns_list),
                    "loaded_prompt_count": len(prompts_payload),
                },
            }
        # Legacy compatibility is handled above for pre-upgrade generation-0
        # chats. Never adopt a prior deleted/reset lifetime's tagged rows.
        return None
    turn_cache: dict[str, list[list[dict[str, Any]]]] = {}
    chunks = _chunk_turn_refs(session_key, turn_cache)
    total_turns = sum(chunk.turn_count for chunk in chunks)
    turns: list[dict[str, Any]] = []
    if total_turns <= 0:
        return None
    before_ordinal = _decode_page_cursor(before)
    upper_ordinal = total_turns if before_ordinal is None else min(before_ordinal, total_turns)
    for chunk in reversed(chunks):
        if len(turns) >= page_limit:
            break
        if chunk.start_ordinal >= upper_ordinal:
            continue
        local_upper = min(chunk.turn_count, upper_ordinal - chunk.start_ordinal)
        if local_upper <= 0:
            continue
        chunk_turns = _cached_chunk_turns(session_key, chunk.chunk_id, turn_cache)
        local_upper = min(local_upper, len(chunk_turns))
        for turn_index in range(local_upper - 1, -1, -1):
            ordinal = chunk.start_ordinal + turn_index
            record = next(
                (row for row in chunk_turns[turn_index] if _is_user_transcript_row(row)), None,
            )
            created_at = record.get("created_at_ms") if record is not None else None
            turns.append({
                "ordinal": ordinal,
                "label": _turn_label(record, ordinal),
                "created_at": created_at if type(created_at) is int else None,
                # Direct page cursor: loading with this cursor returns a window
                # whose newest turn is this one, so a navigator can jump to any
                # turn without knowing the cursor encoding.
                "cursor": _encode_page_cursor(ordinal + 1),
            })
            if len(turns) >= page_limit:
                break
    if not turns:
        return None
    turns.reverse()
    first_ordinal = cast(int, turns[0]["ordinal"])
    has_more = first_ordinal > 0
    return {
        "schemaVersion": WEBUI_TRANSCRIPT_SCHEMA_VERSION,
        "sessionKey": session_key,
        "turns": turns,
        "total_turn_count": total_turns,
        "page": {
            "before_cursor": _encode_page_cursor(first_ordinal) if has_more else None,
            "has_more_before": has_more,
            "loaded_turn_count": len(turns),
        },
    }


def transcript_stem(session_key: str) -> str:
    return _transcript_stem(session_key)


def transcript_manifest_path(session_key: str) -> Path:
    return _webui_transcript_manifest_path(session_key)


def transcript_rotation_intent_path(session_key: str) -> Path:
    return _transcript_rotation_intent_path(session_key)


def transcript_segment_path(session_key: str, segment_id: str) -> Path:
    return _segment_file_path(session_key, segment_id)


def transcript_fsync_directory(path: Path) -> None:
    _fsync_transcript_directory(path)


def transcript_migrate_legacy(session_key: str) -> None:
    _migrate_legacy_transcript(session_key)


def transcript_recover_rotation(session_key: str) -> None:
    _recover_interrupted_rotation(session_key)


def transcript_read_segment_manifest_state(
    session_key: str,
    *,
    recover_rotation: bool = True,
) -> tuple[list[dict[str, Any]], str | None]:
    return _read_segment_manifest_state(session_key, recover_rotation=recover_rotation)


def transcript_file_name(value: object) -> str | None:
    return _transcript_file_name(value)


def transcript_record_origin(state: SourceState) -> str:
    return _record_origin(state)


def transcript_is_user_row(row: dict[str, Any]) -> bool:
    return _is_user_transcript_row(row)


def transcript_turn_label(record: dict[str, Any] | None, ordinal: int) -> str:
    return _turn_label(record, ordinal)


def transcript_records_with_replay_identity(
    records: list[dict[str, Any]],
    *,
    turn_ordinal: int,
) -> list[dict[str, Any]]:
    return _records_with_replay_identity(records, turn_ordinal=turn_ordinal)


def _record_origin(state: SourceState) -> str:
    parts = [state.store_identity, state.session_key, state.incarnation, state.generation]
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode("ascii")).hexdigest()


def read_transcript_lines(
    session_key: str, *, expected_source: SourceState | None = None,
) -> list[dict[str, Any]]:
    """Read raw display rows, or only rows recorded by the qualified source."""
    if expected_source is not None and expected_source.session_key != session_key:
        return []
    _migrate_legacy_transcript(session_key)
    lines: list[dict[str, Any]] = []
    for chunk_id in _chunk_ids(session_key):
        if chunk_id == _TRANSCRIPT_ACTIVE_CHUNK_ID:
            lines.extend(_read_transcript_file(active_transcript_path(session_key)))
        else:
            lines.extend(_read_transcript_file(_segment_file_path(session_key, chunk_id)))
    if expected_source is not None:
        origin = _record_origin(expected_source)
        return [line for line in lines if line.get(_RECORD_ORIGIN) == origin]
    return lines


def _preview_candidate_needles(candidates: Sequence[str | None]) -> tuple[bytes, ...] | None:
    """Derive safe raw-byte needles from preview path candidates, or None to disable filtering."""
    needles: list[bytes] = []
    seen: set[bytes] = set()
    for raw in candidates:
        if not isinstance(raw, str):
            continue
        cleaned = unquote(raw.strip().strip("`"))
        if not cleaned or len(cleaned) > 4096:
            continue
        normalized = normpath(cleaned.replace("\\", "/"))
        name = PurePosixPath(normalized).name
        if not name or name in {".", ".."} or '"' in name or "\\" in name:
            return None
        for variant in (
            name.encode("utf-8"),
            name.replace(" ", "%20").encode("utf-8"),
            quote(name, safe="").encode("ascii"),
        ):
            if variant and variant not in seen:
                seen.add(variant)
                needles.append(variant)
    return tuple(needles) if needles else None


def read_transcript_lines_for_preview(
    session_key: str,
    *,
    candidates: Sequence[str | None],
    canonical_events_loader: Callable[[Sequence[str]], Mapping[str, Mapping[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Read display transcript rows relevant to file-preview reference resolution.

    Skips decoding/JSON-parsing multi-MB records (e.g. large tool outputs or
    inline media) that cannot mention any candidate filename, while keeping
    user turn markers, consolidated text references, and small streaming deltas
    so turn grouping stays exact.
    """
    needles = _preview_candidate_needles(candidates)
    if needles is None:
        return hydrate_consolidated_transcript_lines(
            read_transcript_lines(session_key),
            canonical_events_loader,
        )
    _migrate_legacy_transcript(session_key)
    matched: list[dict[str, Any]] = []
    for chunk_id in _chunk_ids(session_key):
        path = (
            active_transcript_path(session_key)
            if chunk_id == _TRANSCRIPT_ACTIVE_CHUNK_ID
            else _segment_file_path(session_key, chunk_id)
        )
        try:
            with open(path, "rb") as raw_file:
                for raw_line in raw_file:
                    if not raw_line.strip():
                        continue
                    has_needle = any(needle in raw_line for needle in needles)
                    is_small_marker = (
                        len(raw_line) <= 4096
                        and (
                            b'"user"' in raw_line
                            or b'"user_message"' in raw_line
                            or b'"delta"' in raw_line
                        )
                    )
                    is_text_ref = (
                        canonical_events_loader is not None
                        and len(raw_line) <= 65536
                        and b'"_webui_text_ref"' in raw_line
                    )
                    if not (has_needle or is_small_marker or is_text_ref):
                        continue
                    try:
                        obj = json.loads(raw_line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    if isinstance(obj, dict):
                        matched.append(cast(dict[str, Any], obj))
        except OSError:
            continue
    return hydrate_consolidated_transcript_lines(matched, canonical_events_loader)


def webui_transcript_signature(session_key: str) -> tuple[tuple[str, int, int], ...]:
    """Return a cheap content signature for a session's transcript chunks."""
    _migrate_legacy_transcript(session_key)
    entries: list[tuple[str, int, int]] = []
    for chunk_id in _chunk_ids(session_key):
        path = (
            active_transcript_path(session_key)
            if chunk_id == _TRANSCRIPT_ACTIVE_CHUNK_ID
            else _segment_file_path(session_key, chunk_id)
        )
        try:
            info = path.stat()
        except OSError:
            entries.append((chunk_id, 0, 0))
            continue
        entries.append((chunk_id, info.st_size, info.st_mtime_ns))
    return tuple(entries)


def _write_transcript_lines(
    session_key: str,
    rows: list[dict[str, Any]],
    *,
    expected_source: SourceState | None = None,
) -> None:
    delete_webui_transcript(session_key)
    path = webui_transcript_path(session_key)
    _write_records_to_path(path, rows)
    _rotate_active_transcript_if_needed(session_key)
    try:
        from kohaku.webui.transcript_index import on_transcript_rewritten

        on_transcript_rewritten(session_key, expected_source=expected_source)
    except OSError as exc:
        logger.debug("transcript index rewrite update skipped for {}: {}", session_key, exc)


def _append_to_active_transcript(
    session_key: str,
    obj: dict[str, Any],
) -> tuple[Path, int, int, os.stat_result]:
    raw = _record_json_line(obj)
    line_bytes = (raw + "\n").encode("utf-8")
    if len(line_bytes) - 1 > _MAX_TRANSCRIPT_FILE_BYTES:
        msg = "webui transcript line too large"
        raise ValueError(msg)
    path = active_transcript_path(session_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with media_publication(obj), open(path, "ab") as f:
        f.write(line_bytes)
        f.flush()
        os.fsync(f.fileno())
        active_info = os.fstat(f.fileno())
        end_byte = active_info.st_size
        start_byte = end_byte - len(line_bytes)
        _fsync_transcript_directory(path.parent)
    return path, start_byte, end_byte, active_info


def _now_ms() -> int:
    return int(time.time() * 1000)


def _valid_created_at_ms(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and value >= 0 and value < 10_000_000_000_000_000:
        return int(value)
    return None


def _record_for_append(obj: dict[str, Any]) -> dict[str, Any]:
    if _valid_created_at_ms(obj.get("created_at_ms")) is not None:
        return obj
    record = dict(obj)
    record["created_at_ms"] = _now_ms()
    return record


def append_transcript_object(session_key: str, obj: dict[str, Any]) -> None:
    record = _record_for_append(obj)
    path, start_byte, end_byte, active_info = _append_to_active_transcript(session_key, record)
    try:
        from kohaku.webui.transcript_index import on_transcript_record_appended

        on_transcript_record_appended(
            session_key,
            record=record,
            active_path=path,
            start_byte=start_byte,
            end_byte=end_byte,
            active_info=active_info,
        )
    except OSError as exc:
        logger.debug("transcript index append update skipped for {}: {}", session_key, exc)
    if record.get("event") == "turn_end":
        _rotate_active_transcript_if_needed(session_key)


def append_session_message_input(
    session_key: str,
    *,
    content: str,
    created_at_ms: int,
    session_message: Mapping[str, Any],
) -> None:
    """Append one admitted cross-session user input to its WebUI transcript."""
    chat_id = _chat_id_from_session_key(session_key)
    if chat_id is None:
        return
    event = build_user_transcript_event(chat_id, content)
    if event is None:
        return
    event["created_at_ms"] = created_at_ms
    event["session_message"] = dict(session_message)
    append_transcript_object(session_key, event)


def normalize_webui_turn_id(value: Any) -> str:
    if isinstance(value, str):
        candidate = value.strip()
        if _WEBUI_TURN_ID_RE.fullmatch(candidate):
            return candidate
    return str(uuid.uuid4())


def webui_message_source(metadata: dict[str, Any] | None) -> dict[str, str] | None:
    raw = (metadata or {}).get(WEBUI_MESSAGE_SOURCE_METADATA_KEY)
    if not isinstance(raw, dict):
        return None
    source_metadata = cast(dict[str, Any], raw)
    kind = source_metadata.get("kind")
    if not isinstance(kind, str) or not is_automation_kind(kind):
        return None
    source: dict[str, str] = {"kind": kind}
    label = source_metadata.get("label")
    if isinstance(label, str) and label.strip():
        source["label"] = label.strip()
    return source


class WebUITranscriptRecorder:
    """Prepare and persist WebUI wire events without leaking UI rules into channels."""

    def __init__(
        self, log: Any = logger, *, sessions: SessionManager | None = None,
    ) -> None:
        self._log = log
        self._sessions = sessions
        self._turn_sequences: dict[tuple[str, str], int] = {}

    def client_turn_metadata(self, value: Any) -> dict[str, str]:
        return {WEBUI_TURN_METADATA_KEY: normalize_webui_turn_id(value)}

    def prepare_event(
        self,
        chat_id: str,
        event: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
        phase: str | None = None,
        include_source: bool = False,
    ) -> None:
        if include_source and (source := webui_message_source(metadata)):
            event["source"] = source
        self._annotate_turn(chat_id, event, metadata, phase)

    def prepare_and_append(
        self,
        chat_id: str,
        event: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
        phase: str | None = None,
        include_source: bool = False,
        transcript_overrides: dict[str, Any] | None = None,
    ) -> bool:
        self.prepare_event(
            chat_id,
            event,
            metadata=metadata,
            phase=phase,
            include_source=include_source,
        )
        record = dict(event)
        if transcript_overrides:
            record.update(transcript_overrides)
        return self.append(chat_id, record, metadata=metadata)

    def prepare_and_append_stream_event(
        self,
        chat_id: str,
        event: dict[str, Any],
        *,
        completed_text: str | None,
        metadata: dict[str, Any] | None = None,
        phase: str | None = None,
        include_source: bool = False,
    ) -> bool:
        """Annotate every live stream event, but persist only completed segments.

        Delta frames are a transport concern: retaining each token-sized chunk
        would turn rendering cadence into disk-write cadence. The matching end
        event carries the canonical segment text used by history replay.
        """
        self.prepare_event(
            chat_id,
            event,
            metadata=metadata,
            phase=phase,
            include_source=include_source,
        )
        if event.get("event") in {"delta", "reasoning_delta"}:
            return True
        record = dict(event)
        if completed_text is not None:
            record["text"] = completed_text
        return self.append(chat_id, record, metadata=metadata)

    def append_user_message(
        self,
        chat_id: str,
        text: str,
        *,
        metadata: dict[str, Any],
        media_paths: list[str] | None = None,
        attachments: Sequence[Mapping[str, Any]] | None = None,
        cli_apps: list[dict[str, Any]] | None = None,
        mcp_presets: list[dict[str, Any]] | None = None,
        session_mentions: Sequence[Mapping[str, Any]] | None = None,
    ) -> bool:
        if text.strip() == "/stop" and not media_paths:
            return False
        payload = build_user_transcript_event(
            chat_id,
            text,
            media_paths=media_paths,
            attachments=attachments,
            cli_apps=cli_apps,
            mcp_presets=mcp_presets,
            session_mentions=session_mentions,
        )
        if payload is None:
            return False
        return self.prepare_and_append(chat_id, payload, metadata=metadata, phase="user")

    def append_committed_user_message(
        self,
        chat_id: str,
        user_input: CommittedUserInput,
        metadata: dict[str, Any],
    ) -> bool:
        if not isinstance(metadata.get(WEBUI_DISPLAY_SOURCE_KEY), SourceState):
            return False
        payload = build_user_transcript_event(
            chat_id,
            user_input.content,
            media_paths=list(user_input.media_paths),
            attachments=[record.to_dict() for record in user_input.attachments],
            cli_apps=metadata.get("cli_apps"),
            mcp_presets=metadata.get("mcp_presets"),
            session_mentions=metadata.get("session_mentions"),
        )
        if payload is None:
            return False
        payload["created_at_ms"] = user_input.created_at_ms
        payload[_PROMPT_SOURCE_EVENT] = user_input.event_id
        if metadata.get("_home_dispatch"):
            payload["from_home"] = True
        session_message = metadata.get("session_message")
        if isinstance(session_message, Mapping):
            payload["session_message"] = dict(cast(Mapping[str, Any], session_message))
        return self.prepare_and_append(chat_id, payload, metadata=metadata, phase="user")

    def append(
        self,
        chat_id: str,
        event: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        try:
            record: dict[str, Any] = json.loads(json.dumps(event, ensure_ascii=False))
            session_key = webui_session_key(chat_id)
            source = (metadata or {}).get(WEBUI_DISPLAY_SOURCE_KEY)
            sessions = self._sessions
            if isinstance(source, SourceState):
                if source.session_key != session_key:
                    return False
                record[_RECORD_ORIGIN] = _record_origin(source)
                # The lookup can reject late output but cannot supply its origin.
                if sessions is not None and sessions.has_managed_authority:
                    with sessions.locked_session_files():
                        saved = sessions.read_saved_source_metadata(session_key)
                        if saved is None or not saved.state.same_origin(source):
                            # A retired turn does not own a failed write or
                            # recovery marker in the replacement.
                            return True
                        canonical_ref: object = None
                        if record.get("event") == "user":
                            canonical_ref = record.get(_PROMPT_SOURCE_EVENT)
                        elif (
                            record.get("event") in {"stream_end", "message"}
                            and not record.get("kind")
                            and not record.get("merge_next")
                        ):
                            canonical_ref = (metadata or {}).get(WEBUI_DISPLAY_ANSWER_EVENT_ID_KEY)
                        if (
                            isinstance(canonical_ref, str)
                            and canonical_ref
                            and isinstance(record.get("text"), str)
                        ):
                            resolved = sessions.read_canonical_events_by_ids(
                                session_key,
                                [canonical_ref],
                                expected_source=saved.state,
                            )
                            canonical_event = resolved.get(canonical_ref)
                            if (
                                canonical_event is not None
                                and _canonical_event_text(canonical_event) == record["text"]
                            ):
                                record[_TEXT_SOURCE_REF_KEY] = canonical_ref
                                if record.get("event") == "user" and record["text"]:
                                    record[_PROMPT_PREVIEW_KEY] = _prompt_preview_text(
                                        record["text"],
                                    )
                                record.pop("text", None)
                        append_transcript_object(session_key, record)
                    return True
            else:
                record.pop(_RECORD_ORIGIN, None)
                if sessions is not None and sessions.has_managed_authority:
                    with sessions.locked_session_files():
                        resolved = sessions.resolve_session_mode(session_key)
                        if resolved.state != "active" or resolved.mode != "legacy":
                            # Live-only control/inline notices and orphaned events
                            # must not append unbound rows to managed sessions.
                            return True
                        append_transcript_object(session_key, record)
                    return True
            append_transcript_object(session_key, record)
        except (OSError, ValueError, TypeError, SessionModeError) as e:
            self._log.warning("webui transcript append failed: {}", e)
            return False
        return True

    def _next_turn_seq(self, chat_id: str, turn_id: str) -> int:
        key = (chat_id, turn_id)
        seq = self._turn_sequences.get(key, 0) + 1
        self._turn_sequences[key] = seq
        return seq

    def _annotate_turn(
        self,
        chat_id: str,
        event: dict[str, Any],
        metadata: dict[str, Any] | None,
        phase: str | None,
    ) -> None:
        if phase is None:
            return
        turn_id = (metadata or {}).get(WEBUI_TURN_METADATA_KEY)
        if not isinstance(turn_id, str) or not turn_id:
            return
        event["turn_id"] = turn_id
        event["turn_phase"] = phase
        event["turn_seq"] = self._next_turn_seq(chat_id, turn_id)
        if phase == "complete":
            self._turn_sequences.pop((chat_id, turn_id), None)


def _chat_id_from_session_key(session_key: str) -> str | None:
    chat_id = webui_chat_id(session_key)
    if chat_id is None:
        return None
    return chat_id.strip() or None


def _is_user_transcript_row(row: dict[str, Any]) -> bool:
    return row.get("event") == "user" or row.get("role") == "user"


def fork_transcript_before_user_index(
    source_key: str,
    target_key: str,
    before_user_index: int,
) -> bool:
    """Copy transcript rows before a zero-based global user-message index.

    ``before_user_index == user_count`` copies the full transcript prefix. WebUI
    uses that when forking from an assistant reply at the end of a chat.
    """
    copied = _fork_transcript_prefix(read_transcript_lines(source_key), before_user_index)
    if copied is None:
        return False
    target_chat_id = _chat_id_from_session_key(target_key)
    _write_transcript_lines(target_key, [
        {**row, "chat_id": target_chat_id} if target_chat_id is not None else row
        for row in copied
    ])
    return True


def _fork_transcript_prefix(
    lines: list[dict[str, Any]], before_user_index: int,
) -> list[dict[str, Any]] | None:
    if before_user_index < 0 or not lines:
        return None
    copied: list[dict[str, Any]] = []
    user_index = 0
    for row in lines:
        if row.get("event") == WEBUI_FORK_MARKER_EVENT:
            continue
        if _is_user_transcript_row(row):
            if user_index == before_user_index:
                break
            user_index += 1
        copied.append(row)
    return copied if user_index == before_user_index else None


def write_managed_fork_transcript(
    target: SourceState,
    messages: list[dict[str, Any]],
    *,
    parent: SourceSnapshot | None,
    before_user_index: int,
) -> None:
    """Publish a verified display prefix, or rebuild from the committed fork."""
    prefix: list[dict[str, Any]] | None = None
    if parent is not None:
        records = read_transcript_lines(parent.state.session_key, expected_source=parent.state)
        prompt_ids = [
            row["_event_id"] for row in parent.events
            if row.get("role") == "user" and not is_hidden_history_message(row)
        ]
        # Prompt IDs prove positions, not that every reply was published.
        # Never copy a known-incomplete display prefix into a new lifetime.
        if (
            [row.get(_PROMPT_SOURCE_EVENT) for row in records if _is_user_transcript_row(row)] == prompt_ids
            and not _needs_incomplete_turn_recovery(records)
            and not _needs_unfinished_tail_repair(records)
        ):
            prefix = _fork_transcript_prefix(records, before_user_index)
            if prefix is not None:
                parent_events_by_id = {
                    str(ev["_event_id"]): ev
                    for ev in parent.events
                    if isinstance(ev.get("_event_id"), str) and ev.get("_event_id")
                }

                def _load_parent_events(
                    ids: Sequence[str],
                ) -> dict[str, dict[str, Any]]:
                    return {
                        eid: parent_events_by_id[eid]
                        for eid in ids
                        if eid in parent_events_by_id
                    }

                prefix = [
                    {k: v for k, v in rec.items() if k != _TEXT_SOURCE_REF_KEY}
                    for rec in hydrate_consolidated_transcript_lines(
                        prefix,
                        _load_parent_events,
                    )
                ]
    if prefix is None:
        prefix = _session_transcript_rows(target.session_key, messages)
    target_chat_id = _chat_id_from_session_key(target.session_key)
    origin = _record_origin(target)
    _write_transcript_lines(
        target.session_key,
        [
            {**row, "chat_id": target_chat_id, _RECORD_ORIGIN: origin}
            for row in (*prefix, {"event": WEBUI_FORK_MARKER_EVENT})
        ],
        expected_source=target,
    )


def append_fork_marker(session_key: str) -> None:
    """Mark the UI-only boundary where a WebUI fork starts accepting new turns."""
    append_transcript_object(
        session_key,
        {
            "event": WEBUI_FORK_MARKER_EVENT,
            "chat_id": _chat_id_from_session_key(session_key),
        },
    )


def write_session_messages_as_transcript(
    target_key: str,
    messages: list[dict[str, Any]],
) -> None:
    """Write a minimal WebUI transcript from already-truncated session messages."""
    _write_transcript_lines(target_key, _session_transcript_rows(target_key, messages))


def _session_transcript_rows(
    target_key: str, messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    target_chat_id = _chat_id_from_session_key(target_key)
    rows: list[dict[str, Any]] = []
    for msg in messages:
        if is_hidden_history_message(msg):
            continue
        msg = public_history_message(msg)
        role = msg.get("role")
        content = msg.get("content")
        text = content if isinstance(content, str) else ""
        if role == "user":
            row: dict[str, Any] = {"event": "user", "chat_id": target_chat_id, "text": text}
            if isinstance(msg.get("_event_id"), str):
                row[_PROMPT_SOURCE_EVENT] = msg["_event_id"]
            if isinstance(msg.get("attachments"), list):
                row["attachments"] = msg["attachments"]
            media = msg.get("media")
            if isinstance(media, list) and media:
                row["media_paths"] = [
                    str(p) for p in cast(list[Any], media) if isinstance(p, str) and p
                ]
            for key in ("cli_apps", "mcp_presets", "session_mentions"):
                value = msg.get(key)
                if isinstance(value, list) and value:
                    row[key] = json.loads(json.dumps(value, ensure_ascii=False))
        elif role == "assistant" and text.strip():
            row = {"event": "message", "chat_id": target_chat_id, "text": text}
            media = msg.get("media")
            if isinstance(media, list) and media:
                row["media"] = [
                    str(p) for p in cast(list[Any], media) if isinstance(p, str) and p
                ]
        else:
            continue
        rows.append(row)
    return rows


class TranscriptDeletionResult(NamedTuple):
    """Outcome of one display-transcript delete attempt.

    ``remaining`` names every display path that is still readable after the
    attempt. A non-empty tuple means the delete is partial and the same session
    key remains the retry owner.
    """

    deleted: bool
    complete: bool
    remaining: tuple[str, ...]


_pending_transcript_deletions: dict[str, tuple[str, ...]] = {}


def pending_transcript_deletions(session_key: str) -> tuple[str, ...]:
    """Return the display paths a partial delete still owns for retry."""
    return _pending_transcript_deletions.get(session_key, ())


def _remember_pending_transcript_deletion(
    session_key: str,
    remaining: tuple[str, ...],
) -> None:
    if not remaining:
        _pending_transcript_deletions.pop(session_key, None)
        return
    _pending_transcript_deletions[session_key] = remaining
    while len(_pending_transcript_deletions) > _MAX_PENDING_TRANSCRIPT_DELETIONS:
        _pending_transcript_deletions.pop(next(iter(_pending_transcript_deletions)))


def delete_webui_transcript_result(session_key: str) -> TranscriptDeletionResult:
    """Delete every display artifact and report any readable remainder."""
    removed = False
    remaining: list[str] = []
    try:
        _migrate_legacy_transcript(session_key)
    except OSError as e:
        logger.warning("Failed to migrate legacy webui transcript {}: {}", session_key, e)
        legacy_source = _legacy_transcript_path(session_key)
        if (
            legacy_source.is_file()
            and _legacy_owner(legacy_source, session_key) == "own"
        ):
            remaining.append(str(legacy_source))
        legacy_segments = _legacy_transcript_segments_dir(session_key)
        if (
            legacy_segments.is_dir()
            and _legacy_dir_owner(legacy_segments, session_key) == "own"
        ):
            remaining.append(str(legacy_segments))
    path = webui_transcript_path(session_key)
    if path.is_file():
        try:
            path.unlink()
            removed = True
        except OSError as e:
            logger.warning("Failed to delete webui transcript {}: {}", path, e)
            remaining.append(str(path))
    legacy_thread = _legacy_webui_thread_path(session_key)
    if _legacy_owner(legacy_thread, session_key) == "own" and legacy_thread.is_file():
        try:
            legacy_thread.unlink()
            removed = True
        except OSError as e:
            logger.warning("Failed to delete legacy webui transcript {}: {}", legacy_thread, e)
            remaining.append(str(legacy_thread))
    active_glob = f"{_transcript_stem(session_key)}.active.*.jsonl"
    for active_path in sorted(get_webui_dir().glob(active_glob)):
        try:
            active_path.unlink()
            removed = True
        except OSError as e:
            logger.warning("Failed to delete active webui transcript {}: {}", active_path, e)
            remaining.append(str(active_path))
    segments_dir = webui_transcript_segments_dir(session_key)
    if segments_dir.is_dir():
        try:
            shutil.rmtree(segments_dir)
            removed = True
        except OSError as e:
            logger.warning("Failed to delete webui transcript segments {}: {}", segments_dir, e)
            remaining.append(str(segments_dir))
    from kohaku.webui.generated_asset_index import delete_generated_asset_index
    from kohaku.webui.transcript_index import delete_transcript_index

    removed = delete_generated_asset_index(session_key) or removed
    removed = delete_transcript_index(session_key) or removed
    result = TranscriptDeletionResult(
        deleted=removed,
        complete=not remaining,
        remaining=tuple(remaining),
    )
    _remember_pending_transcript_deletion(session_key, result.remaining)
    return result


def delete_webui_transcript(session_key: str) -> bool:
    return delete_webui_transcript_result(session_key).deleted


def normalize_session_mentions_metadata(raw: object) -> list[dict[str, str]]:
    """Validate session-reference metadata crossing a persistence seam."""
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return []
    normalized: list[dict[str, str]] = []
    for raw_item in cast(Sequence[object], raw)[:MAX_SESSION_MENTIONS]:
        if not isinstance(raw_item, Mapping):
            continue
        item = cast(Mapping[str, object], raw_item)
        name = item.get("name")
        session_key = item.get("session_key")
        title = item.get("title")
        handle_id = item.get("id")
        if not isinstance(name, str) or not isinstance(session_key, str):
            continue
        name = name.strip()[:80]
        session_key = session_key.strip()[:512]
        if not name or not session_key or _SESSION_MENTION_NAME_RE.fullmatch(name) is None:
            continue
        mention = {
            "name": name,
            "session_key": session_key,
            "title": title.strip()[:160] if isinstance(title, str) else "",
        }
        if isinstance(handle_id, str) and _SESSION_HANDLE_ID_RE.fullmatch(handle_id):
            mention["id"] = handle_id
        normalized.append(mention)
    return normalized


def normalize_session_message_ui_metadata(raw: object) -> dict[str, Any] | None:
    """Validate session-message provenance at the transcript-to-WebUI boundary."""
    if not isinstance(raw, Mapping):
        return None
    raw_data = cast(Mapping[str, object], raw)
    session = raw_data.get("session")
    message_id = raw_data.get("message_id")
    if (
        not isinstance(message_id, str)
        or not message_id.strip()
        or not isinstance(session, Mapping)
    ):
        return None
    session_data = cast(Mapping[str, object], session)
    handle_id = session_data.get("id")
    name = session_data.get("name")
    if (
        not isinstance(handle_id, str)
        or _SESSION_HANDLE_ID_RE.fullmatch(handle_id) is None
        or not isinstance(name, str)
        or not name.strip()
    ):
        return None
    handle: dict[str, Any] = {
        "id": handle_id.strip()[:128],
        "name": name.strip()[:80],
    }
    return {
        "message_id": message_id.strip()[:128],
        "session": handle,
    }


def build_user_transcript_event(
    chat_id: str,
    text: str,
    *,
    media_paths: list[Any] | None = None,
    attachments: Sequence[object] | None = None,
    cli_apps: list[Any] | None = None,
    mcp_presets: list[Any] | None = None,
    session_mentions: Sequence[Any] | None = None,
) -> dict[str, Any] | None:
    paths = [str(path) for path in (media_paths or []) if path]
    records = [
        dict(cast(Mapping[str, Any], attachment))
        for attachment in (attachments or [])
        if isinstance(attachment, Mapping)
    ]
    if not text and not paths and not records:
        return None
    event: dict[str, Any] = {
        "event": "user",
        "chat_id": chat_id,
        "text": text,
    }
    if paths:
        event["media_paths"] = paths
    if records:
        event["attachments"] = records
    apps = [
        dict(cast(Mapping[str, Any], app))
        for app in (cli_apps or [])
        if isinstance(app, Mapping)
    ]
    if apps:
        event["cli_apps"] = apps
    presets = [
        dict(cast(Mapping[str, Any], preset))
        for preset in (mcp_presets or [])
        if isinstance(preset, Mapping)
    ]
    if presets:
        event["mcp_presets"] = presets
    mentions = normalize_session_mentions_metadata(session_mentions)
    if mentions:
        event["session_mentions"] = mentions
    return event


def _is_legacy_raw_subagent_result(message: dict[str, Any]) -> bool:
    content = message.get("content")
    if not isinstance(content, str):
        return False
    text = content.replace("\r\n", "\n").strip()
    return (
        text.startswith("[Subagent '")
        and "\n\nTask:" in text
        and "\n\nResult:" in text
        and "Summarize this naturally" in text
    )


def _session_user_event(
    session_key: str,
    message: dict[str, Any],
) -> dict[str, Any] | None:
    if message.get("role") != "user":
        return None
    if is_hidden_history_message(message):
        return None
    message = public_history_message(message)
    if _is_legacy_raw_subagent_result(message):
        return None
    content = message.get("content")
    text = content if isinstance(content, str) else ""
    media = media_paths_for_message(message)
    attachments = message.get("attachments")
    cli_apps = message.get("cli_apps")
    mcp_presets = message.get("mcp_presets")
    session_mentions = message.get("session_mentions")
    chat_id = session_key.split(":", 1)[1] if ":" in session_key else session_key
    return build_user_transcript_event(
        chat_id,
        text,
        media_paths=media or None,
        attachments=(
            [
                dict(cast(Mapping[str, Any], item))
                for item in cast(list[object], attachments)
                if isinstance(item, Mapping)
            ]
            if isinstance(attachments, list)
            else None
        ),
        cli_apps=cast(list[Any], cli_apps) if isinstance(cli_apps, list) else None,
        mcp_presets=cast(list[Any], mcp_presets) if isinstance(mcp_presets, list) else None,
        session_mentions=(
            cast(list[Any], session_mentions) if isinstance(session_mentions, list) else None
        ),
    )


def _assistant_text_signature(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _session_assistant_event(
    session_key: str,
    message: dict[str, Any],
) -> dict[str, Any] | None:
    if message.get("role") != "assistant" or is_hidden_history_message(message):
        return None
    message = public_history_message(message)
    content = message.get("content")
    text = content if isinstance(content, str) else ""
    media = message.get("media")
    media_paths = [str(path) for path in cast(list[Any], media)] if isinstance(media, list) else []
    media_paths = [path for path in media_paths if path]
    if not text.strip() and not media_paths:
        return None
    chat_id = session_key.split(":", 1)[1] if ":" in session_key else session_key
    event: dict[str, Any] = {
        "event": "message",
        "chat_id": chat_id,
        "text": text,
    }
    if media_paths:
        event["media"] = media_paths
    latency_ms = message.get("latency_ms")
    if isinstance(latency_ms, int | float) and latency_ms >= 0:
        event["latency_ms"] = int(latency_ms)
    return event


def _session_backfill_turns(
    session_key: str,
    session_messages: list[dict[str, Any]],
) -> list[_SessionBackfillTurn]:
    turns: list[_SessionBackfillTurn] = []
    current_user: dict[str, Any] | None = None
    assistant_records: list[dict[str, Any]] = []

    def flush() -> None:
        if current_user is None or not assistant_records:
            return
        signature = tuple(
            text
            for record in assistant_records
            if (text := _assistant_text_signature(record.get("text")))
        )
        turns.append(
            _SessionBackfillTurn(
                current_user,
                signature,
                tuple(dict(record) for record in assistant_records),
            )
        )

    for message in session_messages:
        role = message.get("role")
        if role == "user":
            flush()
            current_user = _session_user_event(session_key, message)
            assistant_records = []
            continue
        if role == "assistant" and current_user is not None:
            record = _session_assistant_event(session_key, message)
            if record is not None:
                assistant_records.append(record)
    flush()
    return turns


def _turn_ordinal_from_identity(record: dict[str, Any]) -> int | None:
    """Read the transcript turn ordinal that replay identity already encodes.

    Identity is written as ``turn:<ordinal>:record:<index>``. That ordinal is
    the whole-session position of the turn, so it lets a navigator place a turn
    even when only a window of the session is rendered.
    """
    identity = record.get(_WEBUI_REPLAY_IDENTITY_KEY)
    if not isinstance(identity, str) or not identity.startswith("turn:"):
        return None
    _, _, rest = identity.partition("turn:")
    raw = rest.split(":", 1)[0]
    return int(raw) if raw.isdigit() else None


def _prompt_id_from_record(record: dict[str, Any]) -> str | None:
    """Return the stable prompt identifier matching ``transcript_index``."""
    committed = record.get(_PROMPT_SOURCE_EVENT)
    if isinstance(committed, str) and committed:
        return committed
    identity = record.get(_WEBUI_REPLAY_IDENTITY_KEY)
    if not isinstance(identity, str) or not identity.startswith("turn:"):
        return None
    parts = identity.split(":")
    if len(parts) == 4 and parts[0] == "turn" and parts[2] == "record":
        if parts[1].isdigit() and parts[3].isdigit():
            return f"legacy:{int(parts[1])}:{int(parts[3])}"
    return None


def _split_transcript_turns(lines: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    turns: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for rec in lines:
        current.append(rec)
        if rec.get("event") == "turn_end":
            turns.append(current)
            current = []
    if current:
        turns.append(current)
    return turns


def _stable_record_digest(record: dict[str, Any]) -> str:
    persisted = {
        key: value
        for key, value in record.items()
        if key != _WEBUI_REPLAY_IDENTITY_KEY
    }
    raw = json.dumps(
        persisted,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _ensure_replay_identities(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give backfilled/recovered rows a stable identity beside persisted rows."""
    annotated: list[dict[str, Any]] = []
    for fallback_turn_index, turn in enumerate(_split_transcript_turns(lines)):
        anchor = next(
            (
                value
                for record in turn
                if isinstance(
                    value := record.get(_WEBUI_REPLAY_IDENTITY_KEY),
                    str,
                )
                and value
            ),
            None,
        )
        if anchor and ":record:" in anchor:
            turn_identity = anchor.rsplit(":record:", 1)[0]
        else:
            turn_digest = hashlib.sha256(
                "\n".join(_stable_record_digest(record) for record in turn).encode("ascii")
            ).hexdigest()[:16]
            turn_identity = f"legacy:{fallback_turn_index}:{turn_digest}"
        synthetic_occurrences: dict[str, int] = {}
        for record in turn:
            identity = record.get(_WEBUI_REPLAY_IDENTITY_KEY)
            if isinstance(identity, str) and identity:
                annotated.append(record)
                continue
            digest = _stable_record_digest(record)
            occurrence = synthetic_occurrences.get(digest, 0)
            synthetic_occurrences[digest] = occurrence + 1
            annotated.append({
                **record,
                _WEBUI_REPLAY_IDENTITY_KEY: (
                    f"{turn_identity}:synthetic:{digest}:{occurrence}"
                ),
            })
    return annotated


def _transcript_turn_signature(records: list[dict[str, Any]]) -> tuple[str, ...]:
    texts: list[str] = []
    for message in replay_transcript_to_ui_messages(records):
        if message.get("role") != "assistant" or message.get("kind") == "trace":
            continue
        text = _assistant_text_signature(message.get("content"))
        if text:
            texts.append(text)
    return tuple(texts)


def _find_unique_session_turn(
    session_turns: list[_SessionBackfillTurn],
    signature: tuple[str, ...],
    start: int,
) -> int | None:
    if not signature:
        return None
    found: int | None = None
    for index in range(start, len(session_turns)):
        if session_turns[index].assistant_signature != signature:
            continue
        if found is not None:
            return None
        found = index
    return found


def _user_recovery_signature(event: dict[str, Any]) -> str:
    fields = {
        key: event[key]
        for key in ("text", "media_paths", "cli_apps", "mcp_presets", "session_mentions")
        if key in event
    }
    return json.dumps(fields, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _find_unique_session_turn_by_user(
    session_turns: list[_SessionBackfillTurn],
    user_event: dict[str, Any],
) -> _SessionBackfillTurn | None:
    signature = _user_recovery_signature(user_event)
    matches = [
        turn
        for turn in session_turns
        if _user_recovery_signature(turn.user_event) == signature
    ]
    return matches[0] if len(matches) == 1 else None


def _find_tail_session_turn(
    session_turns: list[_SessionBackfillTurn],
    user_event: dict[str, Any],
) -> _SessionBackfillTurn | None:
    """Match the unfinished tail to the newest session turn when it is ambiguous."""
    if not session_turns:
        return None
    signature = _user_recovery_signature(user_event)
    if _user_recovery_signature(session_turns[-1].user_event) == signature:
        return session_turns[-1]
    return _find_unique_session_turn_by_user(session_turns, user_event)


def _is_recoverable_answer_record(record: dict[str, Any]) -> bool:
    event = record.get("event")
    if event in {"delta", "stream_end"}:
        return True
    return event == "message" and record.get("kind") not in {
        "tool_hint",
        "progress",
        "reasoning",
    }


def _needs_incomplete_turn_recovery(lines: list[dict[str, Any]]) -> bool:
    return any(
        record.get("event") == "turn_end"
        and record.get(WEBUI_TRANSCRIPT_INCOMPLETE_KEY) is True
        for record in lines
    )


def _recover_incomplete_turns(
    lines: list[dict[str, Any]],
    session_turns: list[_SessionBackfillTurn],
) -> list[dict[str, Any]]:
    recovered: list[dict[str, Any]] = []
    for turn in _split_transcript_turns(lines):
        turn_end = turn[-1] if turn else None
        if (
            not isinstance(turn_end, dict)
            or turn_end.get("event") != "turn_end"
            or turn_end.get(WEBUI_TRANSCRIPT_INCOMPLETE_KEY) is not True
        ):
            recovered.extend(turn)
            continue

        user_events = [record for record in turn if record.get("event") == "user"]
        if len(user_events) != 1:
            recovered.extend(turn)
            continue
        session_turn = _find_unique_session_turn_by_user(session_turns, user_events[0])
        if session_turn is None or not session_turn.assistant_records:
            recovered.extend(turn)
            continue

        stable_end_ms = _valid_created_at_ms(turn_end.get("created_at_ms"))
        turn_id = turn_end.get("turn_id")
        answer_records: list[dict[str, Any]] = []
        for index, source in enumerate(session_turn.assistant_records):
            answer = dict(source)
            if isinstance(turn_id, str) and turn_id:
                answer["turn_id"] = turn_id
                answer["turn_phase"] = "answer"
            if stable_end_ms is not None:
                answer["created_at_ms"] = max(
                    0,
                    stable_end_ms - len(session_turn.assistant_records) + index,
                )
            answer_records.append(answer)

        # Session history is the durable source of the completed answer. Keep
        # traces/reasoning/file edits, but replace any partial answer fragments.
        recovered.extend(
            record
            for record in turn[:-1]
            if not _is_recoverable_answer_record(record)
        )
        recovered.extend(answer_records)
        completed_end = dict(turn_end)
        completed_end.pop(WEBUI_TRANSCRIPT_INCOMPLETE_KEY, None)
        recovered.append(completed_end)
    return recovered


def _needs_unfinished_tail_repair(lines: list[dict[str, Any]]) -> bool:
    """Whether the newest transcript group has no terminal turn record."""
    turns = _split_transcript_turns(lines)
    if not turns:
        return False
    last = turns[-1]
    return bool(last) and last[-1].get("event") != "turn_end" and any(
        record.get("event") == "user" for record in last
    )


def _repair_unfinished_tail(
    lines: list[dict[str, Any]],
    session_turns: list[_SessionBackfillTurn],
) -> list[dict[str, Any]]:
    """Close a stale tail from the durable session's newest completed turn.

    A gateway restart can leave the active transcript without its final
    ``turn_end``. The session history still has the completed answer; use the
    newest matching session turn to restore the answer and close the project.
    """
    turns = _split_transcript_turns(lines)
    if not turns:
        return lines
    last = turns[-1]
    if not last or last[-1].get("event") == "turn_end":
        return lines
    user_events = [record for record in last if record.get("event") == "user"]
    if len(user_events) != 1:
        return lines
    user_event = user_events[0]
    session_turn = _find_tail_session_turn(session_turns, user_event)
    if session_turn is None or not session_turn.assistant_records:
        return lines

    turn_id = user_event.get("turn_id")
    stable_end_ms = int(time.time() * 1000)
    answer_records: list[dict[str, Any]] = []
    for index, source in enumerate(session_turn.assistant_records):
        answer = dict(source)
        if isinstance(turn_id, str) and turn_id:
            answer["turn_id"] = turn_id
            answer["turn_phase"] = "answer"
        answer["created_at_ms"] = max(
            0,
            stable_end_ms - len(session_turn.assistant_records) + index,
        )
        answer_records.append(answer)

    repaired = [
        record for record in last if not _is_recoverable_answer_record(record)
    ]
    repaired.extend(answer_records)
    repaired.append({
        "event": "turn_end",
        "chat_id": user_event.get("chat_id", ""),
        "turn_id": turn_id,
        "outcome": "completed",
        "created_at_ms": stable_end_ms,
    })
    return [*_flatten_turns(turns[:-1]), *repaired]


def _with_backfilled_user(
    records: list[dict[str, Any]],
    user_event: dict[str, Any],
) -> list[dict[str, Any]]:
    for index, rec in enumerate(records):
        if rec.get("event") in _TURN_DISPLAY_EVENTS:
            return [*records[:index], dict(user_event), *records[index:]]
    return records


def _needs_user_event_backfill(
    lines: list[dict[str, Any]],
    *,
    skip_leading_turn: bool = False,
) -> bool:
    """Whether a turn inside this page is missing its persisted user event.

    A page that starts mid-conversation begins with a *continuation* turn whose
    prompt row lives before the window. That turn is not repairable from this
    page, so treating it as a defect made the condition permanently true: the
    caller then re-read the whole session on every load and still could not
    satisfy it. ``skip_leading_turn`` excludes that continuation.
    """
    turns = _split_transcript_turns(lines)
    if skip_leading_turn and turns:
        turns = turns[1:]
    for turn in turns:
        if any(record.get("event") == "user" for record in turn):
            continue
        if _transcript_turn_signature(turn):
            return True
    return False


def _inject_missing_user_events(
    lines: list[dict[str, Any]],
    session_turns: list[_SessionBackfillTurn],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    session_cursor = 0
    for turn in _split_transcript_turns(lines):
        has_user = any(rec.get("event") == "user" for rec in turn)
        signature = _transcript_turn_signature(turn)
        match_index = _find_unique_session_turn(session_turns, signature, session_cursor)
        if match_index is None:
            out.extend(turn)
            continue
        out.extend(turn if has_user else _with_backfilled_user(turn, session_turns[match_index][0]))
        session_cursor = match_index + 1
    return out


def _format_tool_call_trace(call: Any) -> str | None:
    if not call or not isinstance(call, dict):
        return None
    call_data = cast(dict[str, Any], call)
    fn = call_data.get("function")
    function_data = cast(dict[str, Any], fn) if isinstance(fn, dict) else None
    name = function_data.get("name") if function_data is not None else None
    if not isinstance(name, str) or not name:
        raw_name = call_data.get("name")
        name = raw_name if isinstance(raw_name, str) else ""
    if not name:
        return None
    if name in ("notes", "reminders"):
        return f"{name}()"
    args = (
        function_data.get("arguments") if function_data is not None else None
    ) or call_data.get("arguments")
    if isinstance(args, str) and args.strip():
        return f"{name}({args})"
    if args and isinstance(args, dict):
        return f"{name}({json.dumps(args, ensure_ascii=False)})"
    return f"{name}()"


def tool_trace_lines_from_events(events: Any) -> list[str]:
    if not isinstance(events, list):
        return []
    lines: list[str] = []
    seen: set[str] = set()
    for event in cast(list[Any], events):
        if not event or not isinstance(event, dict):
            continue
        tool_event = cast(dict[str, Any], event)
        if tool_event.get("phase") not in {"start", "end", "error"}:
            continue
        call_id = tool_event.get("call_id")
        if isinstance(call_id, str) and call_id:
            if call_id in seen:
                continue
            seen.add(call_id)
        t = _format_tool_call_trace(tool_event)
        if t:
            lines.append(t)
    return lines


_PHASE_RANK = {"start": 1, "end": 2, "error": 3}

# A single tool call can return megabytes: a file read or command output, and
# provider-shaped results embed base64 image data URLs. The thread projection is
# replayed to every client on open, so ship a bounded preview instead of the
# whole payload; the transcript and the tool result itself keep the full data.
_MAX_TOOL_EVENT_TEXT_CHARS = 4000
_MAX_TOOL_EVENT_FIELD_BYTES = 16 * 1024
_TOOL_EVENT_BOUNDED_FIELDS = ("result", "arguments", "error")
# Structured JSON tool results that the WebUI parses on thread hydration (e.g.
# WorkProposalCard payloads) must not be sliced mid-JSON at 4000 chars.
_STRUCTURED_JSON_RESULT_TOOLS = frozenset({"propose_work_action", "manage_chats", "manage_projects"})


def _bounded_tool_value(value: object, *, max_chars: int = _MAX_TOOL_EVENT_TEXT_CHARS) -> object:
    """Redact inline payloads and long text while preserving the value's shape."""
    if isinstance(value, str):
        if value.startswith("data:") and ";base64," in value:
            head, _, payload = value.partition(";base64,")
            return f"{head};base64,<omitted {len(payload)} chars>"
        if len(value) > max_chars:
            return value[:max_chars]
        return value
    if isinstance(value, list):
        values = cast(list[object], value)
        items = [_bounded_tool_value(item, max_chars=max_chars) for item in values]
        return values if all(new is old for new, old in zip(items, values)) else items
    if isinstance(value, dict):
        entries = cast(dict[object, object], value)
        items = {key: _bounded_tool_value(item, max_chars=max_chars) for key, item in entries.items()}
        return entries if all(items[key] is entries[key] for key in entries) else items
    return value


def _bounded_tool_event(event: dict[str, Any]) -> dict[str, Any]:
    tool_name = event.get("name")
    preserve_structured_result = (
        isinstance(tool_name, str) and tool_name in _STRUCTURED_JSON_RESULT_TOOLS
    )
    bounded: dict[str, Any] | None = None
    for field in _TOOL_EVENT_BOUNDED_FIELDS:
        value = event.get(field)
        if value is None:
            continue
        field_limit = (
            _MAX_TOOL_EVENT_FIELD_BYTES
            if preserve_structured_result and field == "result"
            else _MAX_TOOL_EVENT_TEXT_CHARS
        )
        replacement = _bounded_tool_value(value, max_chars=field_limit)
        if replacement is value:
            continue
        if bounded is None:
            bounded = dict(event)
        bounded[field] = replacement
        bounded[f"{field}_truncated"] = True
        bounded[f"{field}_chars"] = len(json.dumps(value, ensure_ascii=False))
    if bounded is None:
        return event
    # A single over-large field that survived shape-preserving redaction (for
    # example a long list of short entries) falls back to a text preview.
    if len(json.dumps(bounded, ensure_ascii=False).encode("utf-8")) > _MAX_TOOL_EVENT_FIELD_BYTES:
        for field in _TOOL_EVENT_BOUNDED_FIELDS:
            if field in bounded and field in event:
                if preserve_structured_result and field == "result":
                    continue
                bounded[field] = json.dumps(event[field], ensure_ascii=False)[
                    :_MAX_TOOL_EVENT_TEXT_CHARS
                ]
                bounded[f"{field}_truncated"] = True
    return bounded


def _normalize_tool_events(events: Any) -> list[dict[str, Any]]:
    if not isinstance(events, list):
        return []
    out: list[dict[str, Any]] = []
    for event in cast(list[Any], events):
        if not event or not isinstance(event, dict):
            continue
        tool_event = cast(dict[str, Any], event)
        if tool_event.get("phase") not in {"start", "end", "error"}:
            continue
        if not isinstance(tool_event.get("name"), str):
            fn = tool_event.get("function")
            function = cast(dict[str, Any], fn) if isinstance(fn, dict) else None
            if function is None or not isinstance(function.get("name"), str):
                continue
        out.append(_bounded_tool_event(tool_event))
    return out


def _tool_event_key(event: dict[str, Any]) -> str:
    call_id = event.get("call_id")
    if isinstance(call_id, str) and call_id:
        return f"call:{call_id}"
    return _format_tool_call_trace(event) or json.dumps(event, sort_keys=True, ensure_ascii=False)


def _tool_event_file_edit_key(event: dict[str, Any]) -> str | None:
    call_id = event.get("call_id")
    if not isinstance(call_id, str) or not call_id:
        return None
    name = event.get("name")
    if not isinstance(name, str) or not name:
        fn = event.get("function")
        function = cast(dict[str, Any], fn) if isinstance(fn, dict) else None
        name = function.get("name") if function is not None else ""
    if not isinstance(name, str) or name not in _FILE_EDIT_TOOL_NAMES:
        return None
    return f"{call_id}|{name}"


def _merge_tool_events(previous: Any, incoming: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(previous, list) or not previous:
        return incoming
    if not incoming:
        return [
            cast(dict[str, Any], event)
            for event in cast(list[Any], previous)
            if isinstance(event, dict)
        ]
    merged = [
        cast(dict[str, Any], event)
        for event in cast(list[Any], previous)
        if isinstance(event, dict)
    ]
    index_by_key = {_tool_event_key(event): idx for idx, event in enumerate(merged)}
    for event in incoming:
        key = _tool_event_key(event)
        existing_index = index_by_key.get(key)
        if existing_index is None:
            index_by_key[key] = len(merged)
            merged.append(event)
            continue
        existing = merged[existing_index]
        incoming_rank = _PHASE_RANK.get(str(event.get("phase")), 0)
        existing_rank = _PHASE_RANK.get(str(existing.get("phase")), 0)
        if incoming_rank >= existing_rank:
            merged[existing_index] = {**existing, **event}
    return merged


def _file_edit_key(edit: dict[str, Any]) -> str:
    call_id = str(edit.get("call_id") or "")
    tool = str(edit.get("tool") or "")
    path = str(edit.get("path") or "")
    if call_id and path:
        return f"{call_id}|{tool}|{path}"
    if call_id:
        return f"{call_id}|{tool}"
    return f"{tool}|{path}"


def _file_edit_tool_event_key(edit: dict[str, Any]) -> str:
    call_id = str(edit.get("call_id") or "")
    tool = str(edit.get("tool") or "")
    if call_id:
        return f"{call_id}|{tool}"
    return _file_edit_key(edit)


def _message_has_file_edit_for_tool_event(
    message: dict[str, Any],
    event: dict[str, Any],
) -> bool:
    key = _tool_event_file_edit_key(event)
    if not key:
        return False
    edits = message.get("fileEdits")
    if not isinstance(edits, list):
        return False
    return any(
        _file_edit_tool_event_key(cast(dict[str, Any], edit)) == key
        for edit in cast(list[Any], edits)
        if isinstance(edit, dict)
    )


def _filter_covered_file_edit_tool_events(
    messages: list[dict[str, Any]],
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not events:
        return events
    return [
        event
        for event in events
        if not any(_message_has_file_edit_for_tool_event(message, event) for message in messages)
    ]


def _strip_covered_file_edit_tool_hints(
    message: dict[str, Any],
    edits: list[dict[str, Any]],
) -> dict[str, Any]:
    incoming_keys = {
        _file_edit_tool_event_key(edit)
        for edit in edits
    }
    events = message.get("toolEvents")
    if not incoming_keys or not isinstance(events, list):
        return message

    kept_events: list[dict[str, Any]] = []
    removed_trace_lines: set[str] = set()
    changed = False
    for event in cast(list[Any], events):
        if not isinstance(event, dict):
            continue
        tool_event = cast(dict[str, Any], event)
        key = _tool_event_file_edit_key(tool_event)
        if key and key in incoming_keys:
            changed = True
            removed_trace_lines.update(tool_trace_lines_from_events([tool_event]))
            continue
        kept_events.append(tool_event)
    if not changed:
        return message

    raw_traces = message.get("traces")
    if isinstance(raw_traces, list):
        previous_traces = [
            trace for trace in cast(list[Any], raw_traces) if isinstance(trace, str)
        ]
    else:
        content = message.get("content")
        previous_traces = [content] if isinstance(content, str) and content else []
    next_traces = [trace for trace in previous_traces if trace not in removed_trace_lines]
    next_message = {
        **message,
        "traces": next_traces,
        "content": next_traces[-1] if next_traces else "",
    }
    if kept_events:
        next_message["toolEvents"] = kept_events
    else:
        next_message.pop("toolEvents", None)
    return next_message


def _merge_unique_tool_trace_lines(
    previous_traces: list[str],
    lines: list[str],
) -> tuple[list[str], bool]:
    seen_lines = set(previous_traces)
    traces = list(previous_traces)
    added = False
    for line in lines:
        if line in seen_lines:
            continue
        seen_lines.add(line)
        traces.append(line)
        added = True
    return traces, added


def _media_from_signed_urls(value: Any) -> list[dict[str, Any]]:
    media: list[dict[str, Any]] = []
    urls = cast(list[Any], value) if isinstance(value, list) else []
    for m in urls:
        if isinstance(m, dict):
            media_item = cast(dict[str, Any], m)
            if not media_item.get("url"):
                continue
            name = str(media_item.get("name") or "")
            media.append(
                {
                    "kind": _media_kind_from_name(name),
                    "url": str(media_item["url"]),
                    "name": name,
                },
            )
    return media


def replay_transcript_to_ui_messages(
    lines: list[dict[str, Any]],
    *,
    augment_user_media: Callable[[list[str]], list[dict[str, Any]]] | None = None,
    augment_assistant_media: Callable[[list[str]], list[dict[str, Any]]] | None = None,
    augment_assistant_text: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Fold JSONL records into ``UIMessage``-shaped dicts for the WebUI.

    Mirrors the core fold in ``useKohakuStream.ts`` (delta, reasoning,
    message+kind, turn_end). ``augment_user_media`` maps persisted filesystem
    paths to ``{url, name?}`` / attachment dicts the client expects. Assistant
    media gets a separate hook so replay can re-sign outbound attachments after
    a gateway restart instead of reusing stale process-local signed URLs.
    """
    messages: list[dict[str, Any]] = []
    buffer_message_id: str | None = None
    buffer_parts: list[str] = []
    media_reply_texts: set[tuple[str | None, str]] = set()
    deferred_answers: dict[str, list[str]] = {}
    active_activity_segment_id: str | None = None
    active_file_edit_segment_id: str | None = None
    activity_segment_counter = 0
    _ts_base = _now_ms()
    closed_turn_ids: set[str] = set()
    replay_turn_aliases: dict[str, str] = {}
    generated_id_occurrences: dict[str, int] = {}

    def _new_id(prefix: str, idx: int) -> str:
        record = lines[idx] if 0 <= idx < len(lines) else {}
        identity = record.get(_WEBUI_REPLAY_IDENTITY_KEY)
        if not isinstance(identity, str) or not identity:
            identity = f"direct:{idx}:{_stable_record_digest(record)}"
        digest = hashlib.sha256(f"{prefix}\0{identity}".encode("utf-8")).hexdigest()[:16]
        base = f"{prefix}-{digest}"
        occurrence = generated_id_occurrences.get(base, 0)
        generated_id_occurrences[base] = occurrence + 1
        return base if occurrence == 0 else f"{base}-{occurrence}"

    def _created_at_ms(rec: dict[str, Any], idx: int) -> int:
        created_at_ms = _valid_created_at_ms(rec.get("created_at_ms"))
        if created_at_ms is not None:
            return created_at_ms
        return _ts_base + idx

    def _new_activity_segment(*, activate: bool = True) -> str:
        nonlocal active_activity_segment_id, activity_segment_counter
        activity_segment_counter += 1
        segment_id = f"activity-{activity_segment_counter}"
        if activate:
            active_activity_segment_id = segment_id
        return segment_id

    def _turn_fields(rec: dict[str, Any], fallback_phase: str | None = None) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        turn_id = rec.get("turn_id")
        if isinstance(turn_id, str) and turn_id:
            if turn_id in closed_turn_ids:
                fields["turnId"] = replay_turn_aliases.setdefault(
                    turn_id,
                    f"{turn_id}:replay:{idx}",
                )
            else:
                fields["turnId"] = turn_id
        phase = rec.get("turn_phase")
        if isinstance(phase, str) and phase:
            fields["turnPhase"] = phase
        elif fallback_phase:
            fields["turnPhase"] = fallback_phase
        seq = rec.get("turn_seq")
        if type(seq) is int and seq >= 0:
            fields["turnSeq"] = seq
        return fields

    def _source_fields(rec: dict[str, Any]) -> dict[str, Any]:
        source = rec.get("source")
        if not isinstance(source, dict):
            return {}
        source_data = cast(dict[str, Any], source)
        kind = source_data.get("kind")
        if not isinstance(kind, str) or not is_automation_kind(kind):
            return {}
        out: dict[str, Any] = {"source": {"kind": kind}}
        label = source_data.get("label")
        if isinstance(label, str) and label.strip():
            out["source"]["label"] = label.strip()
        return out

    def _same_turn(message: dict[str, Any], turn_fields: dict[str, Any]) -> bool:
        turn_id = turn_fields.get("turnId")
        message_turn_id = message.get("turnId")
        return not turn_id or not message_turn_id or turn_id == message_turn_id

    def _ensure_activity_segment() -> str:
        return active_activity_segment_id or _new_activity_segment()

    def close_activity_for_answer() -> None:
        nonlocal active_activity_segment_id, active_file_edit_segment_id
        active_activity_segment_id = None
        active_file_edit_segment_id = None

    def close_file_edit_phase_before_activity() -> None:
        nonlocal active_activity_segment_id, active_file_edit_segment_id
        if active_file_edit_segment_id:
            active_activity_segment_id = None
            active_file_edit_segment_id = None

    def attach_reasoning_chunk(
        prev: list[dict[str, Any]],
        chunk: str,
        idx: int,
        turn_fields: dict[str, Any] | None = None,
        created_at_ms: int | None = None,
    ) -> None:
        turn_fields = turn_fields or {}
        for i in range(len(prev) - 1, -1, -1):
            candidate = prev[i]
            if candidate.get("role") == "user":
                break
            if candidate.get("kind") == "trace":
                break
            if candidate.get("role") != "assistant":
                continue
            if not _same_turn(candidate, turn_fields):
                break
            content = str(candidate.get("content") or "")
            has_answer = len(content) > 0
            if has_answer:
                break
            # A completed reasoning field is closed even while its assistant
            # placeholder remains streaming for the rest of the turn.
            if (
                candidate.get("reasoningStreaming")
                or (
                    candidate.get("isStreaming")
                    and candidate.get("reasoning") is None
                )
            ):
                prev[i] = {
                    **candidate,
                    "reasoning": (str(candidate.get("reasoning") or "")) + chunk,
                    "reasoningStreaming": True,
                    "activitySegmentId": candidate.get("activitySegmentId") or _ensure_activity_segment(),
                    **turn_fields,
                }
                return
            break
        segment = _ensure_activity_segment()
        prev.append(
            {
                "id": _new_id("as", idx),
                "role": "assistant",
                "content": "",
                "isStreaming": True,
                "reasoning": chunk,
                "reasoningStreaming": True,
                "activitySegmentId": segment,
                **turn_fields,
                "createdAt": created_at_ms if created_at_ms is not None else _ts_base + idx,
            },
        )

    def find_active_placeholder(
        prev: list[dict[str, Any]],
        turn_fields: dict[str, Any] | None = None,
    ) -> str | None:
        turn_fields = turn_fields or {}
        last = prev[-1] if prev else None
        if not last:
            return None
        if last.get("role") != "assistant" or last.get("kind") == "trace":
            return None
        if str(last.get("content") or ""):
            return None
        if not last.get("isStreaming"):
            return None
        if not _same_turn(last, turn_fields):
            return None
        return str(last.get("id"))

    def close_interrupted_assistant() -> None:
        """Close an answer segment before tool activity without changing its semantics.

        The wire protocol already marks answer, reasoning, and activity phases.
        A later tool event does not turn previously emitted answer text into
        reasoning; preserving ``content`` also keeps live and replay projections
        equivalent.
        """
        nonlocal buffer_message_id, buffer_parts
        for i in range(len(messages) - 1, -1, -1):
            candidate = messages[i]
            if candidate.get("role") == "user":
                break
            content = candidate.get("content")
            if (
                candidate.get("role") != "assistant"
                or candidate.get("kind") == "trace"
                or not candidate.get("isStreaming")
                or not isinstance(content, str)
                or not content.strip()
                or candidate.get("media")
            ):
                continue
            messages[i] = {**candidate, "isStreaming": False}
            if buffer_message_id == candidate.get("id"):
                buffer_message_id = None
                buffer_parts = []
            return

    def close_reasoning(prev: list[dict[str, Any]]) -> None:
        for i in range(len(prev) - 1, -1, -1):
            if prev[i].get("reasoningStreaming"):
                prev[i] = {**prev[i], "reasoningStreaming": False}
                return

    def is_reasoning_only_placeholder(m: dict[str, Any]) -> bool:
        return (
            m.get("role") == "assistant"
            and m.get("kind") != "trace"
            and not str(m.get("content") or "").strip()
            and bool(m.get("reasoning"))
            and not m.get("reasoningStreaming")
            and not m.get("media")
        )

    def stamp_completion(
        *,
        latency_ms: int | None = None,
        usage: dict[str, int] | None = None,
        round_usages: list[dict[str, int]] | None = None,
        context_window_tokens: int | None = None,
        context_usage: ContextUsageSnapshot | None = None,
        turn_id: str | None = None,
        completion_turn_seq: int | None = None,
        observation_only: bool = False,
    ) -> None:
        context_fields: dict[str, Any] = {}
        if context_usage is not None and turn_id:
            context_fields["contextUsage"] = {
                "contextTokens": context_usage.context_tokens,
                "contextWindowTokens": context_usage.context_window_tokens,
                **({"completionTurnSeq": completion_turn_seq} if completion_turn_seq is not None else {}),
            }
        for i in range(len(messages) - 1, -1, -1):
            row = messages[i]
            if row.get("role") == "user":
                if context_fields and row.get("turnId") == turn_id:
                    messages[i] = {**row, **context_fields}
                break
            if (row.get("role") == "assistant" and row.get("kind") != "trace"
                    and (not turn_id or row.get("turnId") == turn_id)
                    and (not observation_only or not row.get("isStreaming"))):
                completion: dict[str, Any] = {} if observation_only else {"isStreaming": False}
                if row.get("turnId") == turn_id:
                    completion.update(context_fields)
                if latency_ms is not None:
                    completion["latencyMs"] = latency_ms
                if usage:
                    completion["usage"] = usage
                if round_usages:
                    completion["roundUsages"] = round_usages
                if context_window_tokens is not None:
                    completion["contextWindowTokens"] = context_window_tokens
                messages[i] = {
                    **messages[i],
                    **completion,
                }
                return

    def absorb_complete(extra: dict[str, Any], idx: int, created_at_ms: int) -> None:
        nonlocal active_activity_segment_id, active_file_edit_segment_id
        last = messages[-1] if messages else None
        if last and is_reasoning_only_placeholder(last) and _same_turn(last, extra):
            messages[-1] = {
                **last,
                **extra,
                "isStreaming": False,
                "reasoningStreaming": False,
            }
        else:
            messages.append(
                {
                    "id": _new_id("as", idx),
                    "role": "assistant",
                    "createdAt": created_at_ms,
                    **extra,
                },
            )
        active_activity_segment_id = None
        active_file_edit_segment_id = None

    def find_file_edit_trace_index(
        segment: str | None,
        edits: list[dict[str, Any]],
    ) -> int | None:
        incoming_keys = {_file_edit_key(edit) for edit in edits}
        incoming_tool_event_keys = {
            _file_edit_tool_event_key(edit)
            for edit in edits
        }
        for i in range(len(messages) - 1, -1, -1):
            candidate = messages[i]
            if candidate.get("role") == "user":
                break
            if candidate.get("kind") != "trace":
                continue
            if segment and candidate.get("activitySegmentId") == segment:
                return i
            existing_edits = candidate.get("fileEdits")
            if isinstance(existing_edits, list):
                for existing in cast(list[Any], existing_edits):
                    if not isinstance(existing, dict):
                        continue
                    existing_edit = cast(dict[str, Any], existing)
                    if (
                        _file_edit_key(existing_edit) in incoming_keys
                        or (
                            not existing_edit.get("path")
                            and existing_edit.get("pending")
                            and _file_edit_tool_event_key(existing_edit) in incoming_tool_event_keys
                        )
                    ):
                        return i
        return None

    def trace_message_is_empty(message: dict[str, Any]) -> bool:
        traces = message.get("traces")
        if isinstance(traces, list):
            has_trace = any(
                isinstance(trace, str) and trace.strip()
                for trace in cast(list[Any], traces)
            )
        else:
            has_trace = bool(str(message.get("content") or "").strip())
        return (
            message.get("kind") == "trace"
            and not has_trace
            and not message.get("toolEvents")
            and not message.get("fileEdits")
            and not message.get("media")
        )

    def strip_covered_file_edit_tool_hints_from_recent_messages(
        edits: list[dict[str, Any]],
        turn_fields: dict[str, Any],
    ) -> None:
        nonlocal messages
        if not edits:
            return
        next_messages = list(messages)
        changed = False
        for i in range(len(next_messages) - 1, -1, -1):
            candidate = next_messages[i]
            if candidate.get("role") == "user":
                break
            if candidate.get("kind") != "trace":
                continue
            if not _same_turn(candidate, turn_fields):
                continue
            cleaned = _strip_covered_file_edit_tool_hints(candidate, edits)
            if cleaned is candidate:
                continue
            changed = True
            if trace_message_is_empty(cleaned):
                next_messages.pop(i)
            else:
                next_messages[i] = cleaned
        if changed:
            messages = next_messages

    def upsert_file_edits(
        edits: list[dict[str, Any]],
        idx: int,
        turn_fields: dict[str, Any] | None = None,
        created_at_ms: int | None = None,
    ) -> None:
        nonlocal active_file_edit_segment_id
        turn_fields = turn_fields or {}
        if not edits:
            return
        segment = active_file_edit_segment_id
        if not segment:
            segment = _new_activity_segment(activate=False)
            active_file_edit_segment_id = segment
        close_interrupted_assistant()
        strip_covered_file_edit_tool_hints_from_recent_messages(edits, turn_fields)
        target_index = find_file_edit_trace_index(segment, edits)
        if target_index is not None:
            last = messages[target_index]
            segment = str(last.get("activitySegmentId") or segment or _new_activity_segment(activate=False))
            active_file_edit_segment_id = segment
        else:
            if not segment:
                segment = _new_activity_segment(activate=False)
            active_file_edit_segment_id = segment
            messages.append(
                {
                    "id": _new_id("tr", idx),
                    "role": "tool",
                    "kind": "trace",
                    "content": "",
                    "traces": [],
                    "fileEdits": [],
                    "activitySegmentId": segment,
                    **turn_fields,
                    "createdAt": created_at_ms if created_at_ms is not None else _ts_base + idx,
                },
            )
            target_index = len(messages) - 1
            last = messages[target_index]
        if not segment:
            segment = _new_activity_segment(activate=False)
            active_file_edit_segment_id = segment
        raw_existing: Any = last.get("fileEdits") or []
        existing: list[Any] = list(cast(list[Any], raw_existing)) if isinstance(raw_existing, list) else []
        index_by_key = {
            _file_edit_key(cast(dict[str, Any], edit)): pos
            for pos, edit in enumerate(existing)
            if isinstance(edit, dict)
        }
        for edit in edits:
            key = _file_edit_key(edit)
            pos = index_by_key.get(key)
            if pos is None and edit.get("path"):
                event_key = _file_edit_tool_event_key(edit)
                for existing_pos, existing_edit in enumerate(existing):
                    if (
                        isinstance(existing_edit, dict)
                        and not cast(dict[str, Any], existing_edit).get("path")
                        and cast(dict[str, Any], existing_edit).get("pending")
                        and _file_edit_tool_event_key(cast(dict[str, Any], existing_edit)) == event_key
                    ):
                        pos = existing_pos
                        break
            if pos is not None:
                merged = {**existing[pos], **edit}
                if edit.get("path") and not edit.get("pending"):
                    merged.pop("pending", None)
                existing[pos] = merged
                index_by_key[key] = pos
            else:
                index_by_key[key] = len(existing)
                existing.append(dict(edit))
        messages[target_index] = {
            **last,
            "fileEdits": existing,
            "activitySegmentId": last.get("activitySegmentId") or segment,
            **turn_fields,
        }

    for idx, rec in enumerate(lines):
        ev = rec.get("event")
        if ev == "user":
            if buffer_message_id is not None:
                for message_index, message in enumerate(messages):
                    if message.get("id") == buffer_message_id:
                        messages[message_index] = {
                            **message,
                            "isStreaming": False,
                        }
                        break
                buffer_message_id = None
                buffer_parts = []
            close_reasoning(messages)
            active_activity_segment_id = None
            active_file_edit_segment_id = None
            text = rec.get("text")
            text_s = text if isinstance(text, str) else ""
            media_paths = rec.get("media_paths")
            paths: list[str] = []
            if isinstance(media_paths, list):
                paths = [str(p) for p in cast(list[Any], media_paths) if p]
            media_att: list[dict[str, Any]] | None = None
            if augment_user_media is not None:
                paths = paths or media_paths_for_message(rec)
                if paths:
                    media_att = augment_user_media(paths)
            row: dict[str, Any] = {
                "id": _new_id("u", idx),
                "role": "user",
                "content": text_s,
                **_turn_fields(rec, "user"),
                "createdAt": _created_at_ms(rec, idx),
            }
            turn_ordinal = _turn_ordinal_from_identity(rec)
            if turn_ordinal is not None:
                row["turnOrdinal"] = turn_ordinal
            prompt_id = _prompt_id_from_record(rec)
            if prompt_id is not None:
                row["promptId"] = prompt_id
            if media_att:
                row["media"] = media_att
                if all(m.get("kind") == "image" for m in media_att):
                    row["images"] = [{"url": m.get("url"), "name": m.get("name")} for m in media_att]
            cli_apps = rec.get("cli_apps")
            if isinstance(cli_apps, list) and cli_apps:
                row["cliApps"] = [
                    dict(cast(dict[str, Any], app)) for app in cast(list[Any], cli_apps) if isinstance(app, dict)
                ]
            mcp_presets = rec.get("mcp_presets")
            if isinstance(mcp_presets, list) and mcp_presets:
                row["mcpPresets"] = [
                    dict(cast(dict[str, Any], preset))
                    for preset in cast(list[Any], mcp_presets)
                    if isinstance(preset, dict)
                ]
            session_mentions = normalize_session_mentions_metadata(
                rec.get("session_mentions")
            )
            if session_mentions:
                row["sessionMentions"] = session_mentions
            if rec.get("from_home") is True:
                row["source"] = {"kind": "home"}
            if session_message := normalize_session_message_ui_metadata(
                rec.get("session_message")
            ):
                row["sessionMessage"] = session_message
            messages.append(row)
            continue

        if ev == "delegated_child":
            child_id = rec.get("child_id")
            child_session_key = rec.get("child_session_key")
            profile = rec.get("profile")
            state = rec.get("state")
            if (
                not isinstance(child_id, str)
                or not child_id
                or not isinstance(child_session_key, str)
                or not child_session_key
                or not isinstance(profile, str)
                or not profile
                or not isinstance(state, str)
                or not state
            ):
                continue
            generation = rec.get("runtime_generation")
            if type(generation) is not int or generation < 0:
                generation = 0
            task_label = rec.get("task_label")
            if not isinstance(task_label, str) or len(task_label) > 160:
                task_label = ""
            result_summary = rec.get("result_summary")
            if not isinstance(result_summary, str) or len(result_summary) > 1000:
                result_summary = None
            child: dict[str, Any] = {
                "child_session_key": child_session_key,
                "child_id": child_id,
                "parent_session_key": (
                    rec.get("parent_session_key")
                    if isinstance(rec.get("parent_session_key"), str)
                    else None
                ),
                "profile": profile,
                **({"harness": rec["harness"]} if is_external_harness(rec.get("harness")) else {}),
                **delegated_child_display_fields(rec),
                "state": state,
                "runtime_generation": generation,
                "task_label": task_label,
                "task_label_truncated": rec.get("task_label_truncated") is True,
                "result_summary": result_summary,
                "result_summary_truncated": rec.get("result_summary_truncated") is True,
            }
            outcome = rec.get("outcome")
            child["outcome"] = outcome if isinstance(outcome, str) else None
            turn_id = rec.get("turn_id")
            child["turn_id"] = turn_id if isinstance(turn_id, str) and turn_id else None
            for name in (
                "parent_run_id", "child_run_id", "parent_store_identity",
                "parent_incarnation", "root_key", "root_store_identity",
                "root_incarnation", "child_store_identity", "child_incarnation",
                "pending_approval_id", "blocked_run_id", "result_disposition",
            ):
                value = rec.get(name)
                child[name] = value if isinstance(value, str) and value else None
            spawn_call_id = rec.get("spawn_call_id")
            if isinstance(spawn_call_id, str) and spawn_call_id:
                child["spawn_call_id"] = spawn_call_id
            if state in DELEGATED_CHILD_RUN_TOTAL_STATES:
                for name in DELEGATED_CHILD_RUN_TOTAL_FIELDS:
                    if (total := delegated_child_run_total(rec.get(name))) is not None:
                        child[name] = total
            for name in (
                "parent_generation", "root_generation", "child_generation",
                "run_sequence", "state_sequence", "control_epoch",
            ):
                value = rec.get(name)
                child[name] = value if type(value) is int and value >= 0 else 0
            for name in ("holds_capacity", "can_stop", "owned_work"):
                value = rec.get(name)
                child[name] = value if type(value) is bool else False
            existing_index: int | None = None
            for index, message in enumerate(messages):
                candidate_child = message.get("delegatedChild")
                if (
                    isinstance(candidate_child, dict)
                    and cast(dict[str, Any], candidate_child).get("child_id") == child_id
                ):
                    existing_index = index
                    break
            if existing_index is None:
                messages.append(
                    {
                        "id": f"delegated-child-{child_id}",
                        "role": "assistant",
                        "kind": "delegated_child",
                        "content": "",
                        "delegatedChild": child,
                        "createdAt": _created_at_ms(rec, idx),
                        **({"turnId": turn_id} if isinstance(turn_id, str) and turn_id else {}),
                    }
                )
            else:
                previous_child = messages[existing_index].get("delegatedChild")
                if not isinstance(previous_child, dict):
                    continue
                previous = cast(dict[str, Any], previous_child)
                prior_lifetime = _delegated_child_lifetime(previous)
                next_lifetime = _delegated_child_lifetime(child)
                if prior_lifetime is None or next_lifetime is None or prior_lifetime != next_lifetime:
                    continue
                prior_version = _delegated_child_version(previous)
                next_version = _delegated_child_version(child)
                if next_version < prior_version:
                    continue
                if next_version == prior_version:
                    if _delegated_child_facts(previous) != _delegated_child_facts(child):
                        continue
                    if any(
                        name in previous and name in child and previous[name] != child[name]
                        for name in DELEGATED_CHILD_RUN_TOTAL_FIELDS
                    ):
                        continue
                    if not any(
                        name in child and name not in previous
                        for name in DELEGATED_CHILD_RUN_TOTAL_FIELDS
                    ):
                        continue
                # Omission is compatible with older records, but only within the
                # same child run (the parent run is also shared by follow-ups).
                if (
                    state in DELEGATED_CHILD_RUN_TOTAL_STATES
                    and next_version[0] == prior_version[0]
                    and child["child_run_id"]
                    and child["child_run_id"] == previous.get("child_run_id")
                ):
                    for name in DELEGATED_CHILD_RUN_TOTAL_FIELDS:
                        if name in previous and name not in child:
                            child[name] = previous[name]
                if (
                    next_version[0] == prior_version[0]
                    and child["child_run_id"]
                    and child["child_run_id"] == previous.get("child_run_id")
                ):
                    for name in DELEGATED_CHILD_DISPLAY_TEXT_LIMITS:
                        if name in previous and name not in child:
                            child[name] = previous[name]
                # The child stays with the turn that spawned it, not a follow-up's turn.
                anchor_turn_id = previous.get("turn_id") or child["turn_id"]
                child["turn_id"] = anchor_turn_id
                if "spawn_call_id" not in child and "spawn_call_id" in previous:
                    child["spawn_call_id"] = previous["spawn_call_id"]
                messages[existing_index] = {
                    **messages[existing_index],
                    "delegatedChild": child,
                    **({"turnId": anchor_turn_id} if anchor_turn_id else {}),
                }
            continue

        if ev == "file_edit":
            raw_edits = rec.get("edits")
            if isinstance(raw_edits, list):
                upsert_file_edits(
                    [cast(dict[str, Any], e) for e in cast(list[Any], raw_edits) if isinstance(e, dict)],
                    idx,
                    _turn_fields(rec, "activity"),
                    _created_at_ms(rec, idx),
                )
            continue

        if ev == "delta":
            chunk = rec.get("text")
            if not isinstance(chunk, str):
                continue
            turn_fields = _turn_fields(rec, "answer")
            turn_id = turn_fields.get("turnId")
            turn_captions = [
                caption for tid, caption in media_reply_texts if tid == turn_id and caption
            ]
            if turn_captions and isinstance(turn_id, str):
                combined_deferred = "".join(deferred_answers.get(turn_id, [])) + chunk
                trimmed = combined_deferred.strip()
                if not trimmed or any(c.startswith(trimmed) for c in turn_captions):
                    deferred_answers.setdefault(turn_id, []).append(chunk)
                    continue
                deferred_answers.pop(turn_id, None)
                chunk = combined_deferred
            close_activity_for_answer()
            source_fields = _source_fields(rec)
            adopted = find_active_placeholder(messages, turn_fields) if buffer_message_id is None else None
            if buffer_message_id is None:
                if adopted:
                    buffer_message_id = adopted
                else:
                    buffer_message_id = _new_id("buf", idx)
                    messages.append(
                        {
                            "id": buffer_message_id,
                            "role": "assistant",
                            "content": "",
                            "isStreaming": True,
                            **turn_fields,
                            **source_fields,
                            "createdAt": _created_at_ms(rec, idx),
                        },
                    )
            buffer_parts.append(chunk)
            combined = "".join(buffer_parts)
            for i, m in enumerate(messages):
                if m.get("id") == buffer_message_id:
                    messages[i] = {
                        **m,
                        "content": combined,
                        "isStreaming": True,
                        **turn_fields,
                        **source_fields,
                    }
                    break
            continue

        if ev == "stream_end":
            final_text = rec.get("text")
            if (
                final_text is None
                and isinstance(rec.get(_TEXT_SOURCE_REF_KEY), str)
                and rec[_TEXT_SOURCE_REF_KEY]
            ):
                final_text = ""
            turn_fields = _turn_fields(rec, "answer")
            merge_next = rec.get("resuming") is True and rec.get("merge_next") is True
            turn_id = turn_fields.get("turnId")
            turn_captions = {
                caption for tid, caption in media_reply_texts if tid == turn_id and caption
            }
            if isinstance(turn_id, str) and turn_id in deferred_answers:
                deferred = deferred_answers.pop(turn_id, [])
                if not isinstance(final_text, str):
                    final_text = "".join(deferred)
                if merge_next and final_text:
                    deferred_answers[turn_id] = [final_text]
            if turn_captions and (
                (not isinstance(final_text, str) and buffer_message_id is None)
                or (
                    isinstance(final_text, str)
                    and (not final_text.strip() or final_text.strip() in turn_captions)
                )
            ):
                buffer_message_id = None
                buffer_parts = []
                continue
            source_fields = _source_fields(rec)
            if isinstance(final_text, str):
                if buffer_message_id is None:
                    buffer_message_id = find_active_placeholder(messages, turn_fields)
                if buffer_message_id is None:
                    buffer_message_id = _new_id("buf", idx)
                    messages.append({
                        "id": buffer_message_id,
                        "role": "assistant",
                        "content": "",
                        "isStreaming": True,
                        "createdAt": _created_at_ms(rec, idx),
                    })
                for i, m in enumerate(messages):
                    if m.get("id") == buffer_message_id:
                        messages[i] = {
                            **m,
                            "content": final_text,
                            "isStreaming": True,
                            **turn_fields,
                            **source_fields,
                        }
                        break
                if merge_next:
                    buffer_parts = [final_text]
            elif source_fields and buffer_message_id is not None:
                for i, m in enumerate(messages):
                    if m.get("id") == buffer_message_id:
                        messages[i] = {
                            **m,
                            **turn_fields,
                            **source_fields,
                        }
                        break
            if not merge_next:
                buffer_message_id = None
                buffer_parts = []
            continue

        if ev == "reasoning_delta":
            chunk = rec.get("text")
            if not isinstance(chunk, str) or not chunk:
                continue
            close_file_edit_phase_before_activity()
            attach_reasoning_chunk(
                messages,
                chunk,
                idx,
                _turn_fields(rec, "reasoning"),
                _created_at_ms(rec, idx),
            )
            continue

        if ev == "reasoning_end":
            text = rec.get("text")
            if isinstance(text, str) and text:
                close_file_edit_phase_before_activity()
                attach_reasoning_chunk(
                    messages,
                    text,
                    idx,
                    _turn_fields(rec, "reasoning"),
                    _created_at_ms(rec, idx),
                )
            close_reasoning(messages)
            continue

        if ev == "context_compaction":
            compaction_id = rec.get("compaction_id")
            phase = rec.get("phase")
            if (
                not isinstance(compaction_id, str)
                or not compaction_id
                or phase not in {"started", "succeeded", "failed", "cancelled"}
            ):
                continue
            compaction: dict[str, Any] = {
                "id": compaction_id,
                "phase": phase,
            }
            payload: dict[str, Any] = {
                "id": f"compaction-{compaction_id}",
                "role": "assistant",
                "content": "",
                "kind": "compaction",
                "createdAt": _created_at_ms(rec, idx),
                "compaction": compaction,
                **_turn_fields(rec, "activity"),
            }
            existing = next(
                (
                    message_index
                    for message_index, message in enumerate(messages)
                    if message.get("id") == payload["id"]
                ),
                None,
            )
            if existing is None:
                messages.append(payload)
            else:
                payload["createdAt"] = messages[existing].get(
                    "createdAt",
                    payload["createdAt"],
                )
                messages[existing] = payload
            active_activity_segment_id = None
            active_file_edit_segment_id = None
            continue

        if ev == "message":
            kind = rec.get("kind")
            if kind == "reasoning":
                line = rec.get("text")
                if not isinstance(line, str) or not line:
                    continue
                close_file_edit_phase_before_activity()
                attach_reasoning_chunk(
                    messages,
                    line,
                    idx,
                    _turn_fields(rec, "reasoning"),
                    _created_at_ms(rec, idx),
                )
                close_reasoning(messages)
                continue
            if kind in ("tool_hint", "progress"):
                structured_events = _normalize_tool_events(rec.get("tool_events"))
                visible_structured_events = _filter_covered_file_edit_tool_events(messages, structured_events)
                structured = tool_trace_lines_from_events(visible_structured_events)
                text = rec.get("text")
                if structured:
                    trace_lines = structured
                elif structured_events:
                    trace_lines = []
                elif isinstance(text, str) and text:
                    trace_lines = [text]
                else:
                    trace_lines = []
                if not trace_lines:
                    continue
                segment = _ensure_activity_segment()
                close_interrupted_assistant()
                # A child row sits inside its spawning call's activity, so the call's
                # later events still belong to the trace row before it.
                last_index = len(messages) - 1
                while last_index >= 0 and messages[last_index].get("kind") == "delegated_child":
                    last_index -= 1
                last = messages[last_index] if last_index >= 0 else None
                if (
                    last
                    and last.get("kind") == "trace"
                    and not last.get("isStreaming")
                    and (last.get("activitySegmentId") in (None, segment))
                ):
                    prev_traces = [
                        trace
                        for trace in cast(list[Any], last.get("traces") or [last.get("content")])
                        if isinstance(trace, str)
                    ]
                    if structured:
                        merged_traces, added = _merge_unique_tool_trace_lines(prev_traces, structured)
                        if not added and not visible_structured_events:
                            continue
                    else:
                        merged_traces = prev_traces + trace_lines
                    merged = {
                        **last,
                        "traces": merged_traces,
                        "content": merged_traces[-1],
                        "toolEvents": _merge_tool_events(last.get("toolEvents"), visible_structured_events)
                        if visible_structured_events
                        else last.get("toolEvents"),
                        "activitySegmentId": last.get("activitySegmentId") or segment,
                        **_turn_fields(rec, "activity"),
                    }
                    messages[last_index] = merged
                else:
                    messages.append(
                        {
                            "id": _new_id("tr", idx),
                            "role": "tool",
                            "kind": "trace",
                            "content": trace_lines[-1],
                            "traces": trace_lines,
                            **({"toolEvents": visible_structured_events} if visible_structured_events else {}),
                            "activitySegmentId": segment,
                            **_turn_fields(rec, "activity"),
                            "createdAt": _created_at_ms(rec, idx),
                        },
                    )
                continue

            buffer_message_id = None
            buffer_parts = []
            text = rec.get("text")
            content_s = text if isinstance(text, str) else ""
            media: list[dict[str, Any]] = []
            raw_media = rec.get("media")
            raw_media_list = cast(list[Any], raw_media) if isinstance(raw_media, list) else []
            media_paths = [path for path in raw_media_list if isinstance(path, str) and path]
            if media_paths and augment_assistant_media is not None:
                media = augment_assistant_media(media_paths)
            if not media and (not media_paths or augment_assistant_media is None):
                media = _media_from_signed_urls(rec.get("media_urls"))
            extra: dict[str, Any] = {"content": content_s}
            if media:
                extra["media"] = media
            lat = rec.get("latency_ms")
            if isinstance(lat, (int, float)) and lat >= 0:
                extra["latencyMs"] = int(lat)
            extra.update(_turn_fields(rec, "answer"))
            extra.update(_source_fields(rec))
            absorb_complete(extra, idx, _created_at_ms(rec, idx))
            turn_id = extra.get("turnId")
            if isinstance(turn_id, str):
                deferred_answers.pop(turn_id, None)
            if media and content_s.strip():
                media_reply_texts.add((turn_id, content_s.strip()))
            continue

        if ev == "context_usage":
            turn_id = rec.get("turn_id")
            seq = rec.get("turn_seq")
            if isinstance(turn_id, str) and turn_id and type(seq) is int and seq >= 0:
                stamp_completion(
                    turn_id=turn_id,
                    completion_turn_seq=seq,
                    context_usage=ContextUsageSnapshot.from_value(rec.get("context_usage")),
                    observation_only=True,
                )
            continue

        if ev == "turn_end":
            completion_turn_id = _turn_fields(rec).get("turnId")
            media_reply_texts.clear()
            deferred_answers.clear()
            active_activity_segment_id = None
            active_file_edit_segment_id = None
            turn_id = rec.get("turn_id")
            if isinstance(turn_id, str) and turn_id:
                if turn_id in replay_turn_aliases:
                    replay_turn_aliases.pop(turn_id, None)
                else:
                    closed_turn_ids.add(turn_id)
            for i, m in enumerate(messages):
                if m.get("isStreaming"):
                    messages[i] = {**m, "isStreaming": False}
            lat = rec.get("latency_ms")
            usage = rec.get("usage")
            sanitized_usage = _sanitize_turn_usage(usage)
            raw_round_usages = rec.get("round_usages")
            sanitized_round_usages = (
                [
                    sanitized
                    for item in cast(list[object], raw_round_usages)
                    if (sanitized := _sanitize_turn_usage(item))
                    is not None
                ]
                if isinstance(raw_round_usages, list)
                else None
            )
            context_window = rec.get("context_window_tokens")
            stamp_completion(
                turn_id=completion_turn_id,
                completion_turn_seq=(
                    rec["turn_seq"] if type(rec.get("turn_seq")) is int and rec["turn_seq"] >= 0 else None
                ),
                context_usage=(ContextUsageSnapshot.from_value(rec["context_usage"])
                               if "context_usage" in rec else None),
                latency_ms=int(lat) if isinstance(lat, (int, float)) and lat >= 0 else None,
                usage=sanitized_usage,
                round_usages=sanitized_round_usages,
                context_window_tokens=(
                    int(context_window)
                    if isinstance(context_window, (int, float)) and context_window >= 0
                    else None
                ),
            )
            if rec.get("outcome") == "cancelled":
                messages.append({
                    "id": _new_id("stop", idx),
                    "role": "system",
                    "kind": "run_stopped",
                    "content": "",
                    "createdAt": _created_at_ms(rec, idx),
                    **_turn_fields(rec, "complete"),
                })
            buffer_message_id = None
            buffer_parts = []
            continue

    for i, m in enumerate(messages):
        if (
            augment_assistant_text is not None
            and m.get("role") == "assistant"
            and m.get("kind") != "trace"
            and isinstance(m.get("content"), str)
        ):
            messages[i] = {**m, "content": augment_assistant_text(m["content"])}
        m.pop("isStreaming", None)
        m.pop("reasoningStreaming", None)
    return messages


def fork_boundary_message_count(lines: list[dict[str, Any]]) -> int | None:
    """Return the replayed UI message count before the first fork marker, if any."""
    for idx, rec in enumerate(lines):
        if rec.get("event") != WEBUI_FORK_MARKER_EVENT:
            continue
        return len(replay_transcript_to_ui_messages(lines[:idx]))
    return None


def has_pending_tool_calls(
    lines: list[dict[str, Any]],
    *,
    active_turn_started_at: float | None = None,
    active_turn_id: str | None = None,
    active_turn_transcript_persistence_failed: bool = False,
) -> bool:
    """Return True when the selected transcript tail looks like an unfinished turn."""
    # An older canonical turn can remain unsafe even after a later turn
    # completes. Recovery removes this marker only after matching durable
    # session history, so no later turn_end may hide it.
    if any(
        rec.get(WEBUI_TRANSCRIPT_INCOMPLETE_KEY) is True
        for rec in lines
    ):
        return True
    if active_turn_started_at is not None:
        if active_turn_transcript_persistence_failed:
            return True
        if active_turn_id is None:
            return True
        for rec in reversed(lines):
            transcript_turn_id = rec.get("turn_id")
            if not isinstance(transcript_turn_id, str) or not transcript_turn_id:
                continue
            if transcript_turn_id != active_turn_id:
                return True
            return rec.get("event") != "turn_end"
        return True

    for rec in reversed(lines):
        ev = rec.get("event")
        if ev == "turn_end":
            return False
        if ev == "user":
            return False
        if ev == "message":
            return rec.get("kind") in {"tool_hint", "progress", "reasoning"}
        if ev in {
            "delta",
            "stream_end",
            "reasoning_delta",
            "reasoning_end",
            "file_edit",
        }:
            return True
        if ev in {WEBUI_FORK_MARKER_EVENT}:
            continue
    return False


def has_unfinished_transcript_tail(session_key: str) -> bool:
    """Return whether the active transcript ends in an unfinished turn.

    Recovery runs at gateway startup and only needs the newest, still-active
    turn. Completed turns are rotated into immutable segment files, so reading
    every historical segment here would make restart cost grow with the full
    conversation history.
    """
    _migrate_legacy_transcript(session_key)
    return has_pending_tool_calls(
        _read_transcript_file(active_transcript_path(session_key))
    )


def close_orphaned_transcript_tail(
    session_key: str,
    *,
    outcome: str = "cancelled",
    expected_turn_id: str | None = None,
) -> bool:
    """Append a terminal ``turn_end`` for an orphaned active transcript tail.

    Called during gateway startup recovery after a crash or unclean shutdown
    when no turn is running for ``session_key``. Never clears an explicit
    ``WEBUI_TRANSCRIPT_INCOMPLETE_KEY`` persistence-failure marker.
    """
    _migrate_legacy_transcript(session_key)
    lines = _read_transcript_file(active_transcript_path(session_key))
    if not lines:
        return False
    if any(rec.get(WEBUI_TRANSCRIPT_INCOMPLETE_KEY) is True for rec in lines):
        return False
    if not has_pending_tool_calls(lines):
        return False

    chat_id = _chat_id_from_session_key(session_key) or ""
    turn_id: str | None = None
    source_origin: str | None = None
    max_seq: int | None = None
    for rec in reversed(lines):
        if rec.get("event") == "turn_end":
            break
        if not chat_id and isinstance(rec.get("chat_id"), str) and rec["chat_id"]:
            chat_id = rec["chat_id"]
        if turn_id is None and isinstance(rec.get("turn_id"), str) and rec["turn_id"]:
            turn_id = rec["turn_id"]
        if (
            source_origin is None
            and isinstance(rec.get(_RECORD_ORIGIN), str)
            and rec[_RECORD_ORIGIN]
        ):
            source_origin = rec[_RECORD_ORIGIN]
        seq = rec.get("turn_seq")
        if type(seq) is int and (max_seq is None or seq > max_seq):
            max_seq = seq
        if rec.get("event") == "user":
            break

    if expected_turn_id is not None and expected_turn_id != turn_id:
        return False

    record: dict[str, Any] = {
        "event": "turn_end",
        "chat_id": chat_id,
        "outcome": outcome,
        "turn_phase": "complete",
        "created_at_ms": int(time.time() * 1000),
    }
    if turn_id is not None:
        record["turn_id"] = turn_id
    if max_seq is not None:
        record["turn_seq"] = max_seq + 1
    if source_origin is not None:
        record[_RECORD_ORIGIN] = source_origin
    append_transcript_object(session_key, record)
    return True


def completed_turn_ids(lines: list[dict[str, Any]]) -> list[str]:
    """Return stable identities for turns with an explicitly persisted completion."""
    completed: list[str] = []
    seen: set[str] = set()
    for rec in lines:
        if (
            rec.get("event") != "turn_end"
            or rec.get(WEBUI_TRANSCRIPT_INCOMPLETE_KEY) is True
        ):
            continue
        turn_id = rec.get("turn_id")
        if not isinstance(turn_id, str) or not turn_id or turn_id in seen:
            continue
        seen.add(turn_id)
        completed.append(turn_id)
    return completed


def _select_indexed_transcript_page(
    session_key: str,
    *,
    expected_source: SourceState | None,
    limit: int | None,
    direction: str | None,
    before: str | None,
    after: str | None,
    around: str | None,
    prompt_id: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Serve a bounded window via the seekable read index or bounded pre-index tail.

    Returns ``None`` only when legacy compatibility selection should run instead.
    """
    from kohaku.webui.transcript_index import (
        decode_window_cursor,
        read_history_window,
        rebuild_transcript_index,
    )

    expected_origin = _record_origin(expected_source) if expected_source is not None else None
    page_limit = _coerce_page_limit(limit)
    is_legacy_adoptable = _legacy_display_rows_adoptable(session_key, expected_source)
    if is_legacy_adoptable:
        if after is not None and _decode_after_cursor(after) is not None:
            return _select_legacy_after_page(session_key, limit=limit, after=after)
        if (around is None and prompt_id is not None) or (
            direction == "around" and around is None
        ):
            return _select_legacy_around_page(session_key, limit=limit, prompt_id=prompt_id)
        if around is not None:
            from kohaku.webui.transcript_index import decode_prompt_locator

            decoded = decode_prompt_locator(around, expected_origin=expected_origin)
            if decoded is not None:
                return _select_legacy_around_page(session_key, limit=limit, prompt_id=decoded[2])
        if (
            after is None
            and around is None
            and prompt_id is None
            and direction not in {"after", "around"}
        ):
            if before is None:
                return None
            _, v2_before = decode_window_cursor(before, expected_origin=expected_origin)
            if not v2_before and _decode_page_cursor(before) is not None:
                return None

    if around is not None or prompt_id is not None or direction == "around":
        window_dir: Literal["latest", "before", "after", "around"] = "around"
        cursor: str | None = None
    elif after is not None or direction == "after":
        window_dir = "after"
        cursor = after
    elif before is not None or direction == "before":
        if before is not None:
            _, is_v2 = decode_window_cursor(before, expected_origin=expected_origin)
            if not is_v2 and _decode_page_cursor(before) is not None:
                if expected_source is None or _legacy_display_rows_adoptable(
                    session_key, expected_source,
                ):
                    return None
        window_dir = "before"
        cursor = before
    else:
        window_dir = "latest"
        cursor = None

    window = read_history_window(
        session_key,
        expected_source=expected_source,
        limit=page_limit,
        direction=window_dir,
        cursor=cursor,
        prompt_locator=around,
        prompt_id=prompt_id,
    )
    if window.status == "oversized_tail":
        rebuild_transcript_index(session_key, expected_source=expected_source)
        window = read_history_window(
            session_key,
            expected_source=expected_source,
            limit=page_limit,
            direction=window_dir,
            cursor=cursor,
            prompt_locator=around,
            prompt_id=prompt_id,
        )
    if window.status == "stale_cursor":
        raise HistoryWindowError(409, "stale_history_cursor")
    if window.status == "not_found":
        raise HistoryWindowError(404, "prompt_not_found")
    if window.status in {"unavailable", "oversized_tail"}:
        raise HistoryWindowError(503, "history_window_unavailable")
    if window.status == "empty":
        if (
            expected_source is not None
            and window_dir == "latest"
            and _legacy_display_rows_adoptable(session_key, expected_source)
        ):
            return None
        return [], {
            "before_cursor": None,
            "after_cursor": None,
            "has_more_before": False,
            "has_more_after": False,
            "loaded_message_count": 0,
            "user_message_offset": 0,
            "coverage": window.coverage,
        }

    loaded_turn_count = (
        window.last_turn_ordinal - window.first_turn_ordinal + 1
        if window.first_turn_ordinal is not None and window.last_turn_ordinal is not None
        else len(_split_transcript_turns(window.lines))
    )
    page: dict[str, Any] = {
        "before_cursor": window.before_cursor,
        "after_cursor": window.after_cursor,
        "has_more_before": window.has_more_before,
        "has_more_after": window.has_more_after,
        "loaded_message_count": 0,
        "loaded_turn_count": loaded_turn_count,
        "coverage": window.coverage,
    }
    if window.first_turn_ordinal is not None:
        page["first_turn_ordinal"] = window.first_turn_ordinal
    if window.last_turn_ordinal is not None:
        page["last_turn_ordinal"] = window.last_turn_ordinal
    if window.total_turn_count is not None:
        page["total_turn_count"] = window.total_turn_count
    if window.total_prompt_count is not None:
        page["total_prompt_count"] = window.total_prompt_count
    if window.user_message_offset is not None:
        page["user_message_offset"] = window.user_message_offset
    if window.target_prompt_id is not None:
        page["target_prompt_id"] = window.target_prompt_id
    return window.lines, page


def build_webui_thread_response(
    session_key: str,
    *,
    augment_user_media: Callable[[list[str]], list[dict[str, Any]]] | None = None,
    augment_assistant_media: Callable[[list[str]], list[dict[str, Any]]] | None = None,
    augment_assistant_text: Callable[[str], str] | None = None,
    session_messages: list[dict[str, Any]] | None = None,
    session_messages_loader: Callable[[], list[dict[str, Any]] | None] | None = None,
    active_turn_started_at: float | None = None,
    active_turn_id: str | None = None,
    active_turn_transcript_persistence_failed: bool = False,
    limit: int | None = None,
    direction: str | None = None,
    before: str | None = None,
    after: str | None = None,
    around: str | None = None,
    prompt_id: str | None = None,
    expected_source: SourceState | None = None,
    canonical_events_loader: Callable[[Sequence[str]], Mapping[str, Mapping[str, Any]]] | None = None,
) -> dict[str, Any] | None:
    """Return a payload compatible with ``WebuiThreadPersistedPayload``."""
    paginated = (
        limit is not None
        or direction is not None
        or before is not None
        or after is not None
        or around is not None
        or prompt_id is not None
    )
    use_indexed = (
        expected_source is not None
        or after is not None
        or around is not None
        or prompt_id is not None
        or direction in {"before", "after", "around"}
    )
    selected: tuple[list[dict[str, Any]], dict[str, Any]] | None = None
    if use_indexed:
        selected = _select_indexed_transcript_page(
            session_key,
            expected_source=expected_source,
            limit=limit if paginated else _NO_QUERY_TRANSCRIPT_PAGE_LIMIT,
            direction=direction,
            before=before,
            after=after,
            around=around,
            prompt_id=prompt_id,
        )
    if selected is not None:
        lines, page = selected
    elif paginated:
        lines, page = _select_transcript_page(session_key, limit=limit, before=before)
    else:
        lines, page = _select_transcript_page(
            session_key,
            limit=_NO_QUERY_TRANSCRIPT_PAGE_LIMIT,
            before=None,
        )
    if not lines and active_turn_started_at is None:
        return None
    lines = hydrate_consolidated_transcript_lines(lines, canonical_events_loader)
    # A page that does not begin at the first turn starts with a continuation
    # whose prompt row lives before the window. That turn cannot be repaired
    # from this page, so it must not make the condition permanently true.
    starts_mid_conversation = bool(page and page.get("has_more_before"))
    needs_user_backfill = _needs_user_event_backfill(
        lines,
        skip_leading_turn=starts_mid_conversation,
    )
    needs_incomplete_recovery = _needs_incomplete_turn_recovery(lines)
    needs_tail_repair = (
        active_turn_started_at is None
        and _needs_unfinished_tail_repair(lines)
    )
    if (
        session_messages is None
        and session_messages_loader is not None
        and (needs_user_backfill or needs_incomplete_recovery or needs_tail_repair)
    ):
        session_messages = session_messages_loader()
    if session_messages and (needs_user_backfill or needs_incomplete_recovery or needs_tail_repair):
        session_turns = _session_backfill_turns(session_key, session_messages)
        if needs_tail_repair:
            lines = _repair_unfinished_tail(lines, session_turns)
            needs_incomplete_recovery = _needs_incomplete_turn_recovery(lines)
        if needs_user_backfill:
            lines = _inject_missing_user_events(lines, session_turns)
        if needs_incomplete_recovery:
            lines = _recover_incomplete_turns(lines, session_turns)
    lines = _ensure_replay_identities(lines)
    fork_boundary = fork_boundary_message_count(lines)
    msgs = replay_transcript_to_ui_messages(
        lines,
        augment_user_media=augment_user_media,
        augment_assistant_media=augment_assistant_media,
        augment_assistant_text=augment_assistant_text,
    )
    payload: dict[str, Any] = {
        "schemaVersion": WEBUI_TRANSCRIPT_SCHEMA_VERSION,
        "sessionKey": session_key,
        "messages": msgs,
        "completed_turn_ids": completed_turn_ids(lines),
        "has_pending_tool_calls": has_pending_tool_calls(
            lines,
            active_turn_started_at=active_turn_started_at,
            active_turn_id=active_turn_id,
            active_turn_transcript_persistence_failed=(
                active_turn_transcript_persistence_failed
            ),
        ),
        "active_turn_id": active_turn_id,
    }
    page["loaded_message_count"] = len(msgs)
    payload["page"] = page
    if fork_boundary is not None:
        payload["fork_boundary_message_count"] = fork_boundary
    return payload
