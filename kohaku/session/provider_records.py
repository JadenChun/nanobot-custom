"""Private provider reasoning records kept beside, never inside, session history.

Encrypted Responses reasoning items (see
`kohaku.providers.openai_responses.reasoning_replay`) are provider state, not
transcript. They live in one append-only JSONL file per session under
`.provider-records/` and are keyed by the canonical assistant `_event_id`
they accompanied. The store is a best-effort cache: it is never a source of
truth, a missing, damaged or stale record only costs one turn of reasoning
continuity, and no failure here may fail or poison a turn.

A record is bound to the session origin `(incarnation, generation)` and tagged
with the provider route and model that produced it. Records with another origin
are ignored on read and dropped on the next write; records with another route tag
are never returned to a caller replaying for a different route.

Layout of one line::

    {"v":1,"event_id":str,"kind":"reasoning","provider":str,"model":str,
     "items":[...],"created_at":str,"origin":{"incarnation":str,"generation":int}}
"""

from __future__ import annotations

import copy
import errno
import json
import os
import stat
import uuid
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from kohaku.providers.openai_responses.reasoning_replay import (
    REASONING_REPLAY_KEY,
    extract_reasoning_replay,
    reasoning_replay_of,
)

if TYPE_CHECKING:
    from kohaku.session.manager import JsonlSessionStore

PROVIDER_RECORD_DIRECTORY = ".provider-records"
PROVIDER_RECORD_SUFFIX = ".jsonl"
MAX_RECORD_BYTES = 256 * 1024
MAX_FILE_BYTES = 8 * 1024 * 1024
_SCHEMA = 1
_KIND_REASONING = "reasoning"

Origin = tuple[str, int]


@dataclass(frozen=True, slots=True)
class ProviderRecord:
    """One validated reasoning record plus its exact serialized line."""

    event_id: str
    provider: str
    model: str
    items: list[dict[str, Any]]
    origin: Origin
    line: bytes

    def payload(self) -> dict[str, Any]:
        return {"provider": self.provider, "model": self.model, "items": self.items}


def _directory(backend: JsonlSessionStore) -> Path:
    return backend.sessions_dir / PROVIDER_RECORD_DIRECTORY


def records_path(backend: JsonlSessionStore, key: str) -> Path:
    return _directory(backend) / f"{backend.storage_key(key)}{PROVIDER_RECORD_SUFFIX}"


def _open_flags() -> int:
    return getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno != errno.EINVAL:
            raise
    finally:
        os.close(fd)


def _ensure_directory(backend: JsonlSessionStore) -> Path:
    directory = _directory(backend)
    if directory.is_symlink():
        raise OSError(errno.ELOOP, "provider record directory is a symlink")
    created = not directory.exists()
    directory.mkdir(mode=0o700, exist_ok=True)
    directory.chmod(0o700)
    if created:
        _fsync_directory(backend.sessions_dir)
    return directory


def _origin_of(value: object) -> Origin | None:
    if not isinstance(value, dict):
        return None
    data = cast(dict[str, Any], value)
    incarnation, generation = data.get("incarnation"), data.get("generation")
    if not isinstance(incarnation, str) or not incarnation or type(generation) is not int:
        return None
    return incarnation, generation


def _parse_line(raw: bytes) -> ProviderRecord | None:
    """Validate one stored line; anything unexpected is dropped, never repaired."""
    if not raw or len(raw) > MAX_RECORD_BYTES + 1:
        return None
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict):
        return None
    data = cast(dict[str, Any], value)
    event_id, provider, model = data.get("event_id"), data.get("provider"), data.get("model")
    origin = _origin_of(data.get("origin"))
    items = data.get("items")
    if (
        data.get("v") != _SCHEMA
        or data.get("kind") != _KIND_REASONING
        or not isinstance(event_id, str)
        or not event_id
        or not isinstance(provider, str)
        or not isinstance(model, str)
        or origin is None
        or not isinstance(items, list)
    ):
        return None
    payload = extract_reasoning_replay(cast(list[object], items), provider=provider, model=model)
    if payload is None:
        return None
    return ProviderRecord(
        event_id=event_id,
        provider=provider,
        model=model,
        items=cast(list[dict[str, Any]], payload["items"]),
        origin=origin,
        line=raw if raw.endswith(b"\n") else raw + b"\n",
    )


def _read_bytes(path: Path) -> bytes | None:
    """Bounded tail read of a regular, non-symlink file; a cut first line is dropped."""
    try:
        fd = os.open(path, os.O_RDONLY | _open_flags())
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return None
        size = info.st_size
        truncated = size > MAX_FILE_BYTES
        if truncated:
            os.lseek(fd, size - MAX_FILE_BYTES, os.SEEK_SET)
        chunks: list[bytes] = []
        remaining = MAX_FILE_BYTES
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    finally:
        os.close(fd)
    data = b"".join(chunks)
    if truncated:
        cut = data.find(b"\n")
        data = b"" if cut < 0 else data[cut + 1 :]
    return data


def _scan(path: Path) -> list[ProviderRecord] | None:
    """Every valid record in file order, or None when the file is absent/unreadable."""
    data = _read_bytes(path)
    if data is None:
        return None
    records: list[ProviderRecord] = []
    # A final segment without a newline is a torn append and is never trusted.
    for raw in data.split(b"\n")[:-1]:
        record = _parse_line(raw + b"\n")
        if record is not None:
            records.append(record)
    return records


def _latest(records: Iterable[ProviderRecord]) -> list[ProviderRecord]:
    """Keep the newest record per event id, in order of last write."""
    latest: dict[str, ProviderRecord] = {}
    for record in records:
        latest.pop(record.event_id, None)
        latest[record.event_id] = record
    return list(latest.values())


def _serialize(event_id: str, payload: Mapping[str, Any], origin: Origin) -> bytes | None:
    checked = reasoning_replay_of({REASONING_REPLAY_KEY: payload})
    if checked is None or not event_id:
        return None
    provider, model = cast(str, checked["provider"]), cast(str, checked["model"])
    replay = extract_reasoning_replay(
        cast(list[object], checked["items"]), provider=provider, model=model,
    )
    if replay is None:
        return None
    record = {
        "v": _SCHEMA,
        "event_id": event_id,
        "kind": _KIND_REASONING,
        "provider": provider,
        "model": model,
        "items": replay["items"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "origin": {"incarnation": origin[0], "generation": origin[1]},
    }
    try:
        line = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    except (TypeError, ValueError, UnicodeError):
        return None
    if len(line) > MAX_RECORD_BYTES:
        logger.debug("Skipping oversized provider reasoning record ({} bytes)", len(line))
        return None
    return line


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def _remove_path(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return
    _fsync_directory(path.parent)


def _rewrite(backend: JsonlSessionStore, key: str, lines: Sequence[bytes]) -> None:
    """Atomically replace the file with `lines` (or remove it when empty)."""
    path = records_path(backend, key)
    if not lines:
        _remove_path(path)
        return
    directory = _ensure_directory(backend)
    tmp = directory / f".{path.name}.{uuid.uuid4().hex}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _open_flags(), 0o600)
    try:
        try:
            _write_all(fd, b"".join(lines))
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise
    _fsync_directory(directory)


def _probe(path: Path) -> tuple[bool, Origin | None, int]:
    """Pre-append probe: (exists, origin of the first line, size; -1 for a torn tail)."""
    try:
        fd = os.open(path, os.O_RDONLY | _open_flags())
    except FileNotFoundError:
        return False, None, 0
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise OSError(errno.EINVAL, "provider record file is not regular")
        size = info.st_size
        if size == 0:
            return True, None, 0
        if os.pread(fd, 1, size - 1) != b"\n":
            return True, None, -1
        head = os.pread(fd, MAX_RECORD_BYTES + 2, 0)
    finally:
        os.close(fd)
    cut = head.find(b"\n")
    record = _parse_line(head[: cut + 1]) if cut >= 0 else None
    return True, record.origin if record is not None else None, size


def _append_lines(
    backend: JsonlSessionStore,
    key: str,
    entries: Sequence[tuple[str, bytes]],
    origin: Origin,
) -> None:
    path = records_path(backend, key)
    addition = b"".join(line for _, line in entries)
    exists, first_origin, size = _probe(path)
    plain = not exists or size == 0 or (
        size > 0 and first_origin == origin and size + len(addition) <= MAX_FILE_BYTES
    )
    if not plain:
        # Stale origin, damaged head/tail, or over the file cap: validate, drop
        # what no longer belongs, evict oldest-first, then replace atomically.
        replaced = {event_id for event_id, _ in entries}
        retained = [
            r.line for r in _latest(_scan(path) or [])
            if r.origin == origin and r.event_id not in replaced
        ]
        total = len(addition) + sum(len(line) for line in retained)
        while retained and total > MAX_FILE_BYTES:
            total -= len(retained.pop(0))
        _rewrite(backend, key, [*retained, addition])
        return
    directory = _ensure_directory(backend)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | _open_flags(), 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "provider record file is not regular")
        _write_all(fd, addition)
        os.fsync(fd)
    finally:
        os.close(fd)
    if not exists:
        _fsync_directory(directory)


def append_records(
    backend: JsonlSessionStore,
    key: str,
    entries: Iterable[tuple[str, Mapping[str, Any]]],
    *,
    origin: Origin,
) -> int:
    """Best-effort append of `(event_id, payload)` pairs; returns how many were stored.

    Never raises: a failed side write must not fail, retry or poison the turn.
    """
    try:
        lines = [
            (event_id, line) for event_id, payload in entries
            if (line := _serialize(event_id, payload, origin)) is not None
        ]
        if not lines:
            return 0
        with backend.locked_session_files():
            _append_lines(backend, key, lines, origin)
        return len(lines)
    except Exception as exc:
        logger.debug("Provider reasoning record write skipped: {}", type(exc).__name__)
        return 0


def append_record(
    backend: JsonlSessionStore,
    key: str,
    event_id: str,
    payload: Mapping[str, Any],
    *,
    origin: Origin,
) -> bool:
    return append_records(backend, key, [(event_id, payload)], origin=origin) == 1


def read_replay_payloads(
    backend: JsonlSessionStore,
    key: str,
    *,
    origin: Origin,
    provider: str,
    model: str,
    exclude_event_ids: Collection[str] = (),
) -> dict[str, dict[str, Any]]:
    """Return `event_id -> payload` for records of this origin and route tag.

    Records of another origin or route, or in `exclude_event_ids` (covered by a
    checkpoint), are skipped. Records of a stale origin and records covered by a
    checkpoint are garbage and are dropped from the file lazily here. Never raises.
    """
    try:
        records = _scan(records_path(backend, key))
    except Exception as exc:
        logger.debug("Provider reasoning record read skipped: {}", type(exc).__name__)
        return {}
    if not records:
        return {}
    excluded = frozenset(exclude_event_ids)
    result: dict[str, dict[str, Any]] = {}
    garbage = False
    for record in _latest(records):
        if record.origin != origin or record.event_id in excluded:
            garbage = True
            continue
        if record.provider == provider and record.model == model:
            result[record.event_id] = record.payload()
    if garbage:
        prune_records(backend, key, origin=origin, drop_event_ids=excluded)
    return result


def attach_payloads(nodes: Iterable[Any], payloads: Mapping[str, Mapping[str, Any]]) -> int:
    """Rejoin payloads onto assistant nodes' own message objects, in place.

    Nodes only need `event_id` and `message`. The key is attached to the very
    message a request ledger compares and copies, never to a parallel copy, and
    every persistence boundary already strips it again.
    """
    attached = 0
    for node in nodes:
        payload = payloads.get(node.event_id)
        message = node.message
        if payload is None or message.get("role") != "assistant":
            continue
        message[REASONING_REPLAY_KEY] = copy.deepcopy(dict(payload))
        attached += 1
    return attached


def prune_records(
    backend: JsonlSessionStore,
    key: str,
    *,
    origin: Origin,
    drop_event_ids: Collection[str] = (),
) -> bool:
    """Lazy GC: drop other-origin records and records for `drop_event_ids`.

    Rewrites only when something would be removed. Never raises.
    """
    try:
        with backend.locked_session_files():
            records = _scan(records_path(backend, key))
            if records is None:
                return False
            dropped = frozenset(drop_event_ids)
            kept = [
                r for r in _latest(records)
                if r.origin == origin and r.event_id not in dropped
            ]
            if len(kept) == len(records):
                return False
            _rewrite(backend, key, [r.line for r in kept])
            return True
    except Exception as exc:
        logger.debug("Provider reasoning record prune skipped: {}", type(exc).__name__)
        return False


def remove_records(backend: JsonlSessionStore, key: str) -> None:
    """Drop the records file of a deleted or reset session; absence is success."""
    _remove_path(records_path(backend, key))


def remove_records_quietly(backend: JsonlSessionStore, key: str) -> None:
    """Lifecycle-hook variant: a leftover sidecar must never fail delete, reset or save."""
    try:
        remove_records(backend, key)
    except Exception as exc:
        logger.debug("Provider reasoning record removal skipped: {}", type(exc).__name__)
