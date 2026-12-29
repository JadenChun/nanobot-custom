"""Session-scoped user-facing chat artifacts projection and rebuildable cache.

Unifies generated media, explicit tool-published artifacts, and newly created
deliverable documents/media from a session's display transcript into one
deduplicated, newest-first list. Cached under ``<stem>.index/session-artifacts.json``
so it stays rebuildable, cleans up automatically on session deletion, and never
introduces unowned files into ``get_webui_dir()`` media-retention inventory.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal, TypedDict, cast

from loguru import logger

from kohaku.utils.artifacts import (
    parse_embedded_text_payload,
    select_candidate_artifacts,
    session_artifact_id,
    session_artifact_path_allowed,
)
from kohaku.webui.generated_assets import generated_media_mime
from kohaku.webui.transcript_index import transcript_index_dir

SCHEMA_VERSION = 1
INDEX_VERSION = 1

SessionArtifactKind = Literal["plan", "document", "media"]
SessionArtifactSource = Literal["explicit", "media_tool", "inferred"]

_VALID_KINDS: frozenset[str] = frozenset({"plan", "document", "media"})
_MEDIA_SUBKINDS: frozenset[str] = frozenset({"image", "video", "audio", "media"})
_SOURCE_PRIORITY: dict[SessionArtifactSource, int] = {
    "inferred": 0,
    "media_tool": 1,
    "explicit": 2,
}

_MEDIA_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gif",
        ".svg",
        ".mp4",
        ".webm",
        ".mov",
        ".mp3",
        ".wav",
        ".m4a",
        ".ogg",
    }
)
_DOCUMENT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".html",
        ".htm",
        ".docx",
        ".pptx",
        ".xlsx",
        ".csv",
    }
)
_THUMBNAIL_MIMES_PREFIXES = ("image/", "video/")

_INLINE_PATH_RE = re.compile(r"`([^`\r\n]+)`")
_LINK_PATH_RE = re.compile(r"\[[^\]]+\]\((?:<([^>\r\n]+)>|([^)\s]+))\)")
_QUOTED_ABSOLUTE_PATH_RE = re.compile(r'"((?:/|[A-Za-z]:[\\/])[^"\r\n]+)"|\'((?:/|[A-Za-z]:[\\/])[^\'\r\n]+)\'')
_TOKEN_ABSOLUTE_PATH_RE = re.compile(r"(?:^|[\s(\[=:,])((?:/|[A-Za-z]:[\\/])[^\s`\"'<>()\[\]]+)")
_TOOL_ARGUMENT_PATH_KEYS = ("path", "file_path", "output_path", "output", "dest", "destination")


class IndexedSessionArtifact(TypedDict):
    id: str
    canonicalKey: str
    kind: SessionArtifactKind
    title: str
    path: str
    previewPath: str
    mime: str
    turnId: str
    createdAt: int
    updatedAt: int
    source: SessionArtifactSource


class SessionArtifactItem(TypedDict, total=False):
    id: str
    kind: SessionArtifactKind
    title: str
    path: str
    previewPath: str
    mime: str
    sizeBytes: int | None
    url: str | None
    turnId: str
    createdAt: int
    updatedAt: int
    source: SessionArtifactSource


class SessionArtifactsPayload(TypedDict):
    schemaVersion: int
    sessionKey: str
    total: int
    counts: dict[str, int]
    artifacts: list[SessionArtifactItem]
    next: str | None


def session_artifacts_index_path(session_key: str) -> Path:
    """Return the rebuildable cache path under ``<stem>.index/``."""
    return transcript_index_dir(session_key) / "session-artifacts.json"


def _normalize_key(raw_path: str) -> str:
    return raw_path.replace("\\", "/").strip()


def _created_at_ms(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = int(value)
        if num <= 0:
            return None
        return num if num >= 10_000_000_000 else num * 1000
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp() * 1000)
        except ValueError:
            return None
    return None


def _deliverable_kind_for_path(raw_path: str) -> SessionArtifactKind | None:
    suffix = PurePosixPath(raw_path.replace("\\", "/")).suffix.lower()
    if suffix in _MEDIA_EXTENSIONS:
        return "media"
    if suffix in _DOCUMENT_EXTENSIONS:
        return "document"
    return None


def _normalize_kind(raw_kind: object, *, fallback_path: str, mime: str) -> SessionArtifactKind | None:
    if isinstance(raw_kind, str):
        lowered = raw_kind.strip().lower()
        if lowered == "plan":
            return "plan"
        if lowered == "document":
            return "document"
        if lowered in _MEDIA_SUBKINDS:
            return "media"
    if mime.startswith(("image/", "video/", "audio/")):
        return "media"
    return _deliverable_kind_for_path(fallback_path)


def _guess_mime(path_str: str, raw_mime: object = None) -> str:
    if isinstance(raw_mime, str) and raw_mime.strip():
        return raw_mime.strip()
    guessed = mimetypes.guess_type(path_str)[0]
    return guessed or "application/octet-stream"


def _default_title(path_str: str, raw_title: object = None) -> str:
    if isinstance(raw_title, str) and raw_title.strip():
        return raw_title.strip()
    name = PurePosixPath(path_str.replace("\\", "/")).name
    return name or path_str


def _extract_explicit_artifacts(event: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract structured ``session_artifacts`` emitted by explicit tools."""
    raw_list = event.get("session_artifacts")
    if not isinstance(raw_list, list):
        return []
    out: list[dict[str, Any]] = []
    for entry in cast(list[object], raw_list):
        if not isinstance(entry, Mapping):
            continue
        item = cast(Mapping[str, Any], entry)
        raw_path = item.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        preview_raw = item.get("preview_path") or item.get("previewPath") or raw_path
        preview_path = preview_raw.strip() if isinstance(preview_raw, str) and preview_raw.strip() else raw_path.strip()
        mime = _guess_mime(preview_path, item.get("mime"))
        kind = _normalize_kind(item.get("kind"), fallback_path=preview_path, mime=mime) or "document"
        out.append(
            {
                "kind": kind,
                "title": _default_title(raw_path.strip(), item.get("title") or item.get("name")),
                "path": raw_path.strip(),
                "previewPath": preview_path,
                "mime": mime,
                "createdAt": _created_at_ms(item.get("created_at") or item.get("createdAt")),
                "source": "explicit",
            }
        )
    return out


def _media_artifact_item(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    item = cast(Mapping[str, Any], value)
    raw_path = item.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        return {}
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        return {}
    name = item.get("name")
    title = name.strip() if isinstance(name, str) and name.strip() else path.name
    mime = _guess_mime(title, item.get("mime"))
    return {
        "kind": "media",
        "title": title,
        "path": str(path),
        "previewPath": str(path),
        "mime": mime,
        "createdAt": _created_at_ms(item.get("created_at")),
        "source": "media_tool",
    }


def _extract_media_tool_artifacts(event: Mapping[str, Any]) -> list[dict[str, Any]]:
    structured = event.get("media_artifacts")
    if isinstance(structured, list):
        items = [_media_artifact_item(item) for item in cast(list[object], structured)]
        selected = select_candidate_artifacts([i for i in items if i], None)
        if selected:
            return selected

    result = event.get("result")
    payload: Mapping[str, Any]
    if isinstance(result, str):
        text = result.strip()
        if not text or len(text) > 16 * 1024 * 1024:
            return []
        try:
            parsed: object = json.loads(text)
        except json.JSONDecodeError:
            return []
        if not isinstance(parsed, Mapping):
            return []
        payload = cast(Mapping[str, Any], parsed)
    elif isinstance(result, Mapping):
        payload = cast(Mapping[str, Any], result)
    else:
        return []

    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, list):
        return []
    items = [_media_artifact_item(item) for item in cast(list[object], artifacts)]
    return select_candidate_artifacts(
        [i for i in items if i],
        parse_embedded_text_payload(payload.get("text")),
    )


def _extract_reply_references(text: str) -> list[str]:
    refs = [m.group(1).strip() for m in _INLINE_PATH_RE.finditer(text)]
    refs.extend((m.group(1) or m.group(2) or "").strip() for m in _LINK_PATH_RE.finditer(text))
    return [r.split("?", 1)[0].split("#", 1)[0] for r in refs if r]


def _extract_observed_absolute_paths(text: str) -> set[str]:
    found: set[str] = set()
    for match in _QUOTED_ABSOLUTE_PATH_RE.finditer(text):
        raw = (match.group(1) or match.group(2) or "").strip()
        if raw and len(raw) <= 4096:
            found.add(raw)
    for match in _TOKEN_ABSOLUTE_PATH_RE.finditer(text):
        raw = match.group(1).rstrip(".,;:)]}").strip()
        if raw and len(raw) <= 4096:
            found.add(raw)
    return found


def collect_session_artifacts(
    records: Sequence[Mapping[str, Any]],
) -> list[IndexedSessionArtifact]:
    """Derive deduplicated, newest-first session artifacts from display transcript lines."""
    by_key: dict[str, IndexedSessionArtifact] = {}
    deleted_keys: set[str] = set()
    observed_by_turn: dict[str, tuple[set[str], int]] = {}
    reply_refs_by_turn: dict[str, tuple[list[str], int]] = {}

    def _upsert(
        *,
        kind: SessionArtifactKind,
        title: str,
        path: str,
        preview_path: str,
        mime: str,
        turn_id: str,
        timestamp: int,
        source: SessionArtifactSource,
    ) -> None:
        canonical = _normalize_key(preview_path)
        if not canonical:
            return
        deleted_keys.discard(canonical)
        existing = by_key.get(canonical)
        if existing is None:
            by_key[canonical] = {
                "id": session_artifact_id(canonical),
                "canonicalKey": canonical,
                "kind": kind,
                "title": title,
                "path": path,
                "previewPath": preview_path,
                "mime": mime,
                "turnId": turn_id,
                "createdAt": timestamp,
                "updatedAt": timestamp,
                "source": source,
            }
            return

        # Upgrade metadata when a higher-priority source arrives, while preserving
        # earliest createdAt and latest updatedAt.
        upgrade = _SOURCE_PRIORITY[source] >= _SOURCE_PRIORITY[existing["source"]]
        by_key[canonical] = {
            "id": existing["id"],
            "canonicalKey": canonical,
            "kind": kind if upgrade else existing["kind"],
            "title": title if upgrade else existing["title"],
            "path": path if upgrade else existing["path"],
            "previewPath": preview_path if upgrade else existing["previewPath"],
            "mime": mime if upgrade else existing["mime"],
            "turnId": turn_id or existing["turnId"],
            "createdAt": min(existing["createdAt"], timestamp) if existing["createdAt"] > 0 and timestamp > 0 else (existing["createdAt"] or timestamp),
            "updatedAt": max(existing["updatedAt"], timestamp),
            "source": source if upgrade else existing["source"],
        }

    legacy_turn = 0
    for record_index, record in enumerate(records):
        ev = record.get("event")
        if ev in ("user", "user_message"):
            legacy_turn += 1
        raw_turn = record.get("turn_id")
        turn_id = raw_turn if isinstance(raw_turn, str) and raw_turn else f"legacy:{legacy_turn}"
        timestamp = _created_at_ms(record.get("created_at_ms")) or (record_index + 1)

        if ev == "file_edit":
            raw_edits = record.get("edits")
            if isinstance(raw_edits, list):
                for raw_edit in cast(list[object], raw_edits):
                    if not isinstance(raw_edit, Mapping):
                        continue
                    edit = cast(Mapping[str, Any], raw_edit)
                    if edit.get("status") != "done" or edit.get("pending"):
                        continue
                    edit_path = edit.get("path")
                    if not isinstance(edit_path, str) or not edit_path.strip():
                        continue
                    abs_raw = edit.get("absolute_path")
                    preview_path = (
                        abs_raw.strip()
                        if isinstance(abs_raw, str) and abs_raw.strip()
                        else edit_path.strip()
                    )
                    canonical = _normalize_key(preview_path)
                    operation = edit.get("operation")
                    if operation == "delete":
                        by_key.pop(canonical, None)
                        deleted_keys.add(canonical)
                        continue
                    if operation == "create":
                        kind = _deliverable_kind_for_path(preview_path)
                        if kind is not None:
                            _upsert(
                                kind=kind,
                                title=_default_title(edit_path.strip()),
                                path=edit_path.strip(),
                                preview_path=preview_path,
                                mime=_guess_mime(preview_path),
                                turn_id=turn_id,
                                timestamp=timestamp,
                                source="inferred",
                            )
                    elif canonical in by_key:
                        existing = by_key[canonical]
                        existing["updatedAt"] = max(existing["updatedAt"], timestamp)
                        existing["turnId"] = turn_id
            continue

        if ev in ("message", "stream_end") and record.get("kind") not in (
            "progress",
            "tool_hint",
            "reasoning",
        ):
            text = record.get("text")
            if isinstance(text, str) and text:
                refs = _extract_reply_references(text)
                if refs:
                    prev_refs, prev_ts = reply_refs_by_turn.get(turn_id, ([], timestamp))
                    prev_refs.extend(refs)
                    reply_refs_by_turn[turn_id] = (prev_refs, max(prev_ts, timestamp))

        raw_events = record.get("tool_events")
        if not isinstance(raw_events, list):
            continue
        for raw_event in cast(list[object], raw_events):
            if not isinstance(raw_event, Mapping):
                continue
            event = cast(Mapping[str, Any], raw_event)
            if event.get("phase") != "end" or event.get("error"):
                continue

            for item in _extract_explicit_artifacts(event):
                item_ts = _created_at_ms(item.get("createdAt")) or timestamp
                _upsert(
                    kind=cast(SessionArtifactKind, item["kind"]),
                    title=str(item["title"]),
                    path=str(item["path"]),
                    preview_path=str(item["previewPath"]),
                    mime=str(item["mime"]),
                    turn_id=turn_id,
                    timestamp=item_ts,
                    source="explicit",
                )

            for item in _extract_media_tool_artifacts(event):
                item_ts = _created_at_ms(item.get("createdAt")) or timestamp
                _upsert(
                    kind="media",
                    title=str(item["title"]),
                    path=str(item["path"]),
                    preview_path=str(item["previewPath"]),
                    mime=str(item["mime"]),
                    turn_id=turn_id,
                    timestamp=item_ts,
                    source="media_tool",
                )

            # Track absolute deliverable paths observed in completed tool arguments/results
            # so shell/script-produced deliverables shared in the same turn's reply surface.
            observed_paths, prev_ts = observed_by_turn.get(turn_id, (set(), timestamp))
            result = event.get("result")
            if isinstance(result, str) and len(result) <= 256 * 1024:
                observed_paths.update(_extract_observed_absolute_paths(result))
            arguments = event.get("arguments")
            if isinstance(arguments, Mapping):
                args = cast(Mapping[str, Any], arguments)
                for key in _TOOL_ARGUMENT_PATH_KEYS:
                    val = args.get(key)
                    if isinstance(val, str):
                        observed_paths.update(_extract_observed_absolute_paths(val))
            if observed_paths:
                observed_by_turn[turn_id] = (observed_paths, max(prev_ts, timestamp))

    # Match assistant-shared deliverable references against paths observed in the same turn.
    for turn_id, (refs, reply_ts) in reply_refs_by_turn.items():
        observed_paths, tool_ts = observed_by_turn.get(turn_id, (set(), reply_ts))
        if not observed_paths:
            continue
        ts = max(reply_ts, tool_ts)
        for ref in refs:
            kind = _deliverable_kind_for_path(ref)
            if kind is None:
                continue
            ref_parts = PurePosixPath(ref.replace("\\", "/")).parts
            ref_suffix = tuple(p for p in ref_parts if p not in {".", ".."})
            if not ref_suffix:
                continue
            matches: list[str] = []
            for candidate in observed_paths:
                cand_parts = PurePosixPath(candidate.replace("\\", "/")).parts
                if len(cand_parts) >= len(ref_suffix) and cand_parts[-len(ref_suffix) :] == ref_suffix:
                    matches.append(candidate)
            if len(matches) != 1:
                continue
            matched = matches[0]
            canonical = _normalize_key(matched)
            if canonical in deleted_keys or canonical in by_key:
                continue
            _upsert(
                kind=kind,
                title=_default_title(ref),
                path=ref,
                preview_path=matched,
                mime=_guess_mime(matched),
                turn_id=turn_id,
                timestamp=ts,
                source="inferred",
            )

    items = list(by_key.values())
    items.sort(key=lambda item: (item["updatedAt"], item["createdAt"], item["id"]), reverse=True)
    return items


def _read_cached_index(session_key: str) -> dict[str, Any] | None:
    path = session_artifacts_index_path(session_key)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cast(dict[str, Any], raw) if isinstance(raw, dict) else None


def _write_cached_index(
    session_key: str,
    *,
    signature: Sequence[Sequence[int | str]],
    artifacts: list[IndexedSessionArtifact],
) -> None:
    path = session_artifacts_index_path(session_key)
    payload = {
        "version": INDEX_VERSION,
        "sessionKey": session_key,
        "signature": [list(item) for item in signature],
        "artifacts": artifacts,
    }
    tmp = path.with_name(f".session-artifacts.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False))
            handle.flush()
        tmp.replace(path)
    except OSError:
        logger.warning("failed to persist session artifacts cache for {}", session_key)
        tmp.unlink(missing_ok=True)


def _validate_indexed_artifact(raw: object) -> IndexedSessionArtifact | None:
    if not isinstance(raw, Mapping):
        return None
    row = cast(Mapping[str, Any], raw)
    kind = row.get("kind")
    source = row.get("source")
    if kind not in _VALID_KINDS or source not in _SOURCE_PRIORITY:
        return None
    str_fields = ("id", "canonicalKey", "title", "path", "previewPath", "mime", "turnId")
    if not all(isinstance(row.get(k), str) for k in str_fields):
        return None
    created_at = row.get("createdAt")
    updated_at = row.get("updatedAt")
    if type(created_at) is not int or type(updated_at) is not int:
        return None
    return {
        "id": cast(str, row["id"]),
        "canonicalKey": cast(str, row["canonicalKey"]),
        "kind": cast(SessionArtifactKind, kind),
        "title": cast(str, row["title"]),
        "path": cast(str, row["path"]),
        "previewPath": cast(str, row["previewPath"]),
        "mime": cast(str, row["mime"]),
        "turnId": cast(str, row["turnId"]),
        "createdAt": created_at,
        "updatedAt": updated_at,
        "source": source,
    }


def load_or_build_session_artifacts_index(
    session_key: str,
    *,
    signature: Sequence[Sequence[int | str]],
    records_loader: Callable[[], Sequence[Mapping[str, Any]]],
) -> list[IndexedSessionArtifact]:
    """Return cached session artifacts when transcript signature matches, else rebuild."""
    expected = [list(item) for item in signature]
    cached = _read_cached_index(session_key)
    if (
        cached is not None
        and cached.get("version") == INDEX_VERSION
        and cached.get("sessionKey") == session_key
        and cached.get("signature") == expected
        and isinstance(cached.get("artifacts"), list)
    ):
        validated: list[IndexedSessionArtifact] = []
        valid = True
        for raw_entry in cast(list[object], cached["artifacts"]):
            parsed = _validate_indexed_artifact(raw_entry)
            if parsed is None:
                valid = False
                break
            validated.append(parsed)
        if valid:
            return validated

    artifacts = collect_session_artifacts(records_loader())
    _write_cached_index(session_key, signature=expected, artifacts=artifacts)
    return artifacts


def _resolve_indexed_file(
    entry: IndexedSessionArtifact,
    *,
    workspace_root: Path | None,
    media_root: Path,
    session_key: str | None,
) -> Path | None:
    try:
        candidate = Path(entry["previewPath"]).expanduser()
        if not candidate.is_absolute():
            if workspace_root is None:
                return None
            candidate = workspace_root / candidate
        lexical = Path(os.path.abspath(candidate))
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None
    if lexical.is_relative_to(media_root / "session-artifacts") and lexical != resolved:
        return None
    if not session_artifact_path_allowed(resolved, media_root=media_root, session_key=session_key):
        return None
    if entry["source"] == "media_tool" and not resolved.is_relative_to(media_root):
        return None
    return resolved if resolved.is_file() else None


def _is_under_root(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def build_session_artifacts_payload(
    indexed: Sequence[IndexedSessionArtifact],
    *,
    session_key: str,
    media_root: Path,
    workspace_root: Path | None = None,
    sign_path: Callable[[Path], Mapping[str, str] | None],
    kind: SessionArtifactKind | None = None,
    cursor: int = 0,
    limit: int | None = 50,
) -> SessionArtifactsPayload:
    """Resolve backing files, sign media thumbnails, and return one paged API response."""
    resolved_media_root = media_root.resolve()
    resolved_workspace = workspace_root.resolve() if workspace_root is not None else None

    resolved_items: list[SessionArtifactItem] = []
    counts: dict[str, int] = {"plan": 0, "document": 0, "media": 0}

    for entry in indexed:
        file_path = _resolve_indexed_file(
            entry, workspace_root=resolved_workspace, media_root=resolved_media_root, session_key=session_key,
        )
        if file_path is None:
            continue

        try:
            size_bytes = file_path.stat().st_size
        except OSError:
            continue

        url: str | None = None
        mime = entry["mime"]
        if entry["source"] == "media_tool":
            mime = generated_media_mime(file_path, mime)
        if entry["kind"] == "media" and mime.startswith(_THUMBNAIL_MIMES_PREFIXES):
            if _is_under_root(file_path, resolved_media_root):
                signed = sign_path(file_path)
                if signed is not None:
                    raw_url = signed.get("url")
                    url = raw_url if isinstance(raw_url, str) and raw_url else None
                elif entry["source"] == "media_tool":
                    continue

        display_path = entry["path"]
        if resolved_workspace is not None and _is_under_root(file_path, resolved_workspace):
            display_path = file_path.relative_to(resolved_workspace).as_posix()

        item_kind = entry["kind"]
        counts[item_kind] = counts.get(item_kind, 0) + 1
        if kind is not None and item_kind != kind:
            continue

        resolved_items.append(
            {
                "id": entry["id"],
                "kind": item_kind,
                "title": entry["title"],
                "path": display_path,
                "previewPath": str(file_path),
                "mime": mime,
                "sizeBytes": size_bytes,
                "url": url,
                "turnId": entry["turnId"],
                "createdAt": entry["createdAt"],
                "updatedAt": entry["updatedAt"],
                "source": entry["source"],
            }
        )

    start = max(0, cursor)
    page = resolved_items[start:] if limit is None else resolved_items[start : start + max(0, limit)]
    next_cursor = start + len(page)
    return {
        "schemaVersion": SCHEMA_VERSION,
        "sessionKey": session_key,
        "total": len(resolved_items),
        "counts": counts,
        "artifacts": page,
        "next": str(next_cursor) if next_cursor < len(resolved_items) else None,
    }


def resolve_session_artifact_path(
    indexed: Sequence[IndexedSessionArtifact],
    raw_path: str | None,
    *,
    workspace_root: Path | None = None,
    media_root: Path | None = None,
    session_key: str | None = None,
) -> Path | None:
    """Resolve ``raw_path`` only if it matches an exact artifact indexed for this session."""
    if not raw_path or not raw_path.strip() or len(raw_path) > 4096:
        return None
    cleaned = raw_path.strip()
    if cleaned.startswith("file://"):
        return None
    normalized = _normalize_key(cleaned)
    resolved_workspace = workspace_root.resolve() if workspace_root is not None else None
    from kohaku.config.paths import inspect_media_dir

    resolved_media_root = (media_root or inspect_media_dir()).resolve()
    try:
        requested_resolved = Path(cleaned).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        requested_resolved = None

    for entry in indexed:
        candidate = _resolve_indexed_file(
            entry, workspace_root=resolved_workspace, media_root=resolved_media_root, session_key=session_key,
        )
        if candidate is None:
            continue
        if (
            _normalize_key(entry["previewPath"]) == normalized
            or _normalize_key(entry["path"]) == normalized
            or _normalize_key(str(candidate)) == normalized
            or (requested_resolved is not None and candidate == requested_resolved)
        ):
            return candidate
    return None
