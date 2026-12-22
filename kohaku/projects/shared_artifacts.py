"""Owner-authorized immutable read-only file snapshots shared with one assignment."""

from __future__ import annotations

import asyncio
import hashlib
import mimetypes
import os
import re
import sqlite3
import stat
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar, overload

from pydantic import BaseModel, ConfigDict, Field, field_validator

from kohaku.projects.models import AssignmentRecord, SourceOrigin, SourceOriginLike, utc_now
from kohaku.projects.protocols import SavedSourceReader
from kohaku.projects.store import (
    RecordNotFoundError,
    WorkStore,
    WorkStoreError,
)
from kohaku.security.workspace_policy import is_path_allowed, is_path_within

if TYPE_CHECKING:
    from kohaku.context_repo.policy import ResourceAccessPolicy


def _decode_assignment_row(row: sqlite3.Row) -> AssignmentRecord:
    ended_raw = row["ended_at"]
    archived_raw = row["archived_at"]
    return AssignmentRecord(
        id=str(row["id"]),
        project_id=str(row["project_id"]),
        outcome_id=str(row["outcome_id"]) if row["outcome_id"] is not None else None,
        role=str(row["role"]),
        origin=SourceOrigin(
            store_identity=str(row["store_identity"]),
            session_key=str(row["session_key"]),
            incarnation=str(row["incarnation"]),
            generation=int(row["generation"]),
        ),
        started_source_revision=int(row["started_source_revision"]),
        ended_source_revision=(
            int(row["ended_source_revision"]) if row["ended_source_revision"] is not None else None
        ),
        active=bool(int(row["active"])),
        revision=int(row["revision"]),
        started_at=datetime.fromisoformat(str(row["started_at"])),
        ended_at=datetime.fromisoformat(str(ended_raw)) if ended_raw is not None else None,
        archived_at=(
            datetime.fromisoformat(str(archived_raw)) if archived_raw is not None else None
        ),
    )

ArtifactStatus = Literal["active", "revoked", "expired"]
DEFAULT_MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024
DEFAULT_SNAPSHOT_TTL_SECONDS = 7 * 24 * 3600.0
_ORPHAN_GRACE_SECONDS = 10 * 60
_SNAPSHOT_FILE_NAME = re.compile(r"(?:art_[0-9a-f]{32}\.blob|\.art_[0-9a-f]{32}\.[0-9a-f]{32}\.tmp)")
_WorkerResult = TypeVar("_WorkerResult")


async def _settle_snapshot_worker(
    worker: asyncio.Task[_WorkerResult],
) -> tuple[_WorkerResult, asyncio.CancelledError | None]:
    """Learn the worker's final outcome even if its caller is cancelled repeatedly."""
    cancellation: asyncio.CancelledError | None = None
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError as exc:
            cancellation = exc
        except BaseException:
            break
    try:
        return worker.result(), cancellation
    except BaseException as exc:
        if cancellation is not None:
            raise cancellation from exc
        raise


class SharedArtifactError(WorkStoreError):
    """Base error for shared immutable snapshot operations."""


class SharedArtifactAccessError(SharedArtifactError):
    """Caller or target assignment is not authorized to share or read the snapshot."""


class SharedArtifactIntegrityError(SharedArtifactError):
    """Snapshot file is missing, altered, symlinked, or fails SHA-256 verification."""


class SharedArtifactValidationError(SharedArtifactError):
    """Invalid snapshot path, size, or lifecycle parameter."""


class SnapshotRetentionPolicy(BaseModel):
    """Explicit retention and cleanup bounds for shared immutable snapshots."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default_ttl_seconds: float | None = DEFAULT_SNAPSHOT_TTL_SECONDS
    revoked_retention_seconds: float = 0.0
    expired_retention_seconds: float = 0.0
    max_byte_size: int = DEFAULT_MAX_SNAPSHOT_BYTES

    @field_validator("default_ttl_seconds")
    @classmethod
    def _validate_ttl(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError("default_ttl_seconds must be positive when set")
        return value

    @field_validator("revoked_retention_seconds", "expired_retention_seconds")
    @classmethod
    def _validate_non_negative(cls, value: float) -> float:
        if value < 0:
            raise ValueError("retention seconds must be non-negative")
        return value

    @field_validator("max_byte_size")
    @classmethod
    def _validate_max_bytes(cls, value: int) -> int:
        if isinstance(value, bool) or value <= 0:
            raise ValueError("max_byte_size must be a positive integer")
        return value


class SharedArtifactRecord(BaseModel):
    """Persisted metadata for one immutable snapshot shared with a named assignment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    project_id: str
    target_assignment_id: str
    source_origin: SourceOrigin
    target_origin: SourceOrigin
    source_path: str
    snapshot_path: str
    sha256_digest: str
    byte_size: int
    media_type: str = "application/octet-stream"
    label: str = ""
    shared_by_actor_id: str
    status: ArtifactStatus = "active"
    revoked_reason: str | None = None
    expires_at: datetime | None = None
    created_at: datetime = Field(default_factory=utc_now)
    revoked_at: datetime | None = None

    @field_validator(
        "id",
        "project_id",
        "target_assignment_id",
        "source_path",
        "snapshot_path",
        "sha256_digest",
        "media_type",
        "shared_by_actor_id",
    )
    @classmethod
    def _validate_required_str(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", None) or "field"
        if not value.strip():
            raise ValueError(f"{field_name} must be non-empty")
        return value

    @field_validator("byte_size")
    @classmethod
    def _validate_byte_size(cls, value: int) -> int:
        if isinstance(value, bool) or value < 0:
            raise ValueError("byte_size must be a non-negative integer")
        return value


class SharedSnapshotContent(BaseModel):
    """Verified snapshot metadata and immutable bytes returned by ``read_snapshot``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    record: SharedArtifactRecord
    data: bytes
    sha256_digest: str

    @property
    def text(self) -> str:
        """Decode snapshot bytes as UTF-8 text."""
        return self.data.decode("utf-8")


def _normalize_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _new_artifact_id() -> str:
    return f"art_{uuid.uuid4().hex}"


def _row_to_artifact(row: sqlite3.Row) -> SharedArtifactRecord:
    raw_status = str(row["status"])
    if raw_status == "active":
        status: ArtifactStatus = "active"
    elif raw_status == "revoked":
        status = "revoked"
    elif raw_status == "expired":
        status = "expired"
    else:
        raise SharedArtifactIntegrityError(f"Invalid shared artifact status {raw_status!r}")
    expires_raw = row["expires_at"]
    revoked_raw = row["revoked_at"]
    return SharedArtifactRecord(
        id=str(row["id"]),
        project_id=str(row["project_id"]),
        target_assignment_id=str(row["target_assignment_id"]),
        source_origin=SourceOrigin(
            store_identity=str(row["source_store_identity"]),
            session_key=str(row["source_session_key"]),
            incarnation=str(row["source_incarnation"]),
            generation=int(row["source_generation"]),
        ),
        target_origin=SourceOrigin(
            store_identity=str(row["target_store_identity"]),
            session_key=str(row["target_session_key"]),
            incarnation=str(row["target_incarnation"]),
            generation=int(row["target_generation"]),
        ),
        source_path=str(row["source_path"]),
        snapshot_path=str(row["snapshot_path"]),
        sha256_digest=str(row["sha256_digest"]),
        byte_size=int(row["byte_size"]),
        media_type=str(row["media_type"]),
        label=str(row["label"]),
        shared_by_actor_id=str(row["shared_by_actor_id"]),
        status=status,
        revoked_reason=str(row["revoked_reason"]) if row["revoked_reason"] is not None else None,
        expires_at=_normalize_utc(datetime.fromisoformat(str(expires_raw)))
        if expires_raw is not None
        else None,
        created_at=_normalize_utc(datetime.fromisoformat(str(row["created_at"]))),
        revoked_at=_normalize_utc(datetime.fromisoformat(str(revoked_raw)))
        if revoked_raw is not None
        else None,
    )


def _open_regular_nofollow(path: Path, *, max_bytes: int) -> bytes:
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise SharedArtifactAccessError(f"Snapshot source path is unreadable or a symlink: {exc}") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise SharedArtifactValidationError("Shared artifact source must be a regular file.")
        if info.st_size > max_bytes:
            raise SharedArtifactValidationError(
                f"Source file exceeds maximum snapshot size ({info.st_size} > {max_bytes})."
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise SharedArtifactValidationError(
                    f"Source file exceeds maximum snapshot size ({total} > {max_bytes})."
                )
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


class SharedArtifactStore:
    """Manages immutable read-only file snapshots shared with named active assignments."""

    def __init__(
        self,
        store: WorkStore,
        *,
        snapshot_root: Path | str | None = None,
        retention_policy: SnapshotRetentionPolicy | None = None,
        max_byte_size: int | None = None,
    ) -> None:
        self._store = store
        self._retention = retention_policy or SnapshotRetentionPolicy()
        self._max_byte_size = (
            max_byte_size if max_byte_size is not None else self._retention.max_byte_size
        )
        if isinstance(self._max_byte_size, bool) or self._max_byte_size <= 0:
            raise SharedArtifactValidationError("max_byte_size must be a positive integer")

        work_root = store.db_path.parent.expanduser().resolve(strict=False)
        raw_root = (
            Path(snapshot_root).expanduser()
            if snapshot_root is not None
            else work_root / "shared_snapshots"
        )
        if not raw_root.is_absolute() or ".." in raw_root.parts:
            raise SharedArtifactValidationError("snapshot_root must be an absolute normalized path")
        if snapshot_root is None and not is_path_within(raw_root, work_root):
            raise SharedArtifactValidationError("snapshot_root must remain inside work store root")
        self._work_root = work_root
        self._snapshot_root = raw_root

    @property
    def work_store(self) -> WorkStore:
        """Return the transaction runner used for snapshot rows and receipt hooks."""
        return self._store

    @property
    def snapshot_root(self) -> Path:
        """Return the controlled directory holding immutable snapshot blobs."""
        return self._snapshot_root

    @property
    def retention_policy(self) -> SnapshotRetentionPolicy:
        """Return the active retention and cleanup policy."""
        return self._retention

    def _ensure_snapshot_root_sync(self) -> Path:
        parent = self._snapshot_root.parent
        parent.mkdir(parents=True, exist_ok=True)
        if self._snapshot_root.is_symlink():
            raise SharedArtifactIntegrityError("Snapshot storage directory cannot be a symlink.")
        self._snapshot_root.mkdir(parents=True, exist_ok=True)
        if self._snapshot_root.is_symlink():
            raise SharedArtifactIntegrityError("Snapshot storage directory cannot be a symlink.")
        info = os.lstat(self._snapshot_root)
        if not stat.S_ISDIR(info.st_mode):
            raise SharedArtifactIntegrityError("Snapshot storage root is not a directory.")
        if os.name != "nt":
            os.chmod(self._snapshot_root, 0o700)
        return self._snapshot_root.resolve(strict=True)

    def _validate_source_path(
        self,
        raw_path: Path | str,
        *,
        allowed_source_roots: Sequence[Path | str] | None,
        source_workspace: Path | str | None,
        resource_policy: ResourceAccessPolicy | None,
    ) -> Path:
        path_text = os.fspath(raw_path)
        if not path_text.strip() or "\0" in path_text:
            raise SharedArtifactValidationError("Source path is empty or contains invalid characters.")

        candidate = Path(path_text).expanduser()
        if ".." in candidate.parts:
            raise SharedArtifactAccessError("Path traversal segments ('..') are not allowed.")

        if not candidate.is_absolute():
            if source_workspace is None:
                raise SharedArtifactAccessError(
                    "Relative source paths require an explicit source_workspace."
                )
            base = Path(source_workspace).expanduser()
            if ".." in base.parts:
                raise SharedArtifactAccessError("source_workspace cannot contain path traversal.")
            candidate = base / candidate

        if candidate.is_symlink():
            raise SharedArtifactAccessError("Symlinks cannot be shared as immutable snapshots.")

        if source_workspace is not None:
            ws_path = Path(source_workspace).expanduser()
            self._reject_symlinks_between(ws_path, candidate)
            if not is_path_within(candidate, ws_path):
                raise SharedArtifactAccessError("Source path escapes source_workspace.")

        if allowed_source_roots is not None:
            resolved_roots = [
                Path(root).expanduser().resolve(strict=False)
                for root in allowed_source_roots
            ]
            if not is_path_allowed(candidate, resolved_roots):
                raise SharedArtifactAccessError(
                    "Source path lies outside the allowed source roots."
                )
            for root in allowed_source_roots:
                root_path = Path(root).expanduser()
                if is_path_within(candidate, root_path):
                    self._reject_symlinks_between(root_path, candidate)

        if resource_policy is not None:
            try:
                resource_policy.validate_path(candidate, "read")
            except Exception as exc:
                raise SharedArtifactAccessError(
                    f"Source path rejected by workspace policy: {exc}"
                ) from exc

        resolved = candidate.resolve(strict=True)
        if is_path_within(resolved, self._snapshot_root) or resolved == self._store.db_path.resolve(
            strict=False
        ):
            raise SharedArtifactAccessError(
                "Private snapshot storage or work database cannot be shared."
            )
        return candidate

    @staticmethod
    def _reject_symlinks_between(root: Path, target: Path) -> None:
        try:
            rel = target.relative_to(root)
        except ValueError:
            return
        cursor = root
        for part in rel.parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise SharedArtifactAccessError(
                    f"Symlink component rejected in source path: {cursor}"
                )

    def _write_readonly_snapshot_sync(self, artifact_id: str, data: bytes) -> tuple[Path, str]:
        root = self._ensure_snapshot_root_sync()
        digest = hashlib.sha256(data).hexdigest()
        target = root / f"{artifact_id}.blob"
        tmp = root / f".{artifact_id}.{uuid.uuid4().hex}.tmp"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(tmp, flags, 0o600)
        try:
            view = memoryview(data)
            written = 0
            while written < len(data):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        except BaseException:
            os.close(fd)
            tmp.unlink(missing_ok=True)
            raise
        os.close(fd)
        try:
            if os.name != "nt":
                os.chmod(tmp, stat.S_IRUSR)
            os.replace(tmp, target)
            if os.name != "nt":
                dir_fd = os.open(root, os.O_RDONLY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
        except BaseException:
            tmp.unlink(missing_ok=True)
            target.unlink(missing_ok=True)
            raise
        return target, digest

    def _read_and_verify_snapshot_sync(self, record: SharedArtifactRecord) -> bytes:
        root = self._ensure_snapshot_root_sync()
        raw_snapshot = Path(record.snapshot_path)
        if ".." in raw_snapshot.parts or raw_snapshot.is_symlink():
            raise SharedArtifactIntegrityError("Snapshot path is invalid or a symlink.")
        if not is_path_within(raw_snapshot, root) or raw_snapshot.parent.resolve(strict=False) != root:
            raise SharedArtifactIntegrityError(
                "Snapshot file path lies outside the controlled snapshot directory."
            )
        flags = os.O_RDONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            fd = os.open(raw_snapshot, flags)
        except OSError as exc:
            raise SharedArtifactIntegrityError(
                f"Snapshot file is missing or inaccessible: {exc}"
            ) from exc
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise SharedArtifactIntegrityError("Snapshot file is not a regular file.")
            chunks: list[bytes] = []
            while True:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                chunks.append(chunk)
            data = b"".join(chunks)
        finally:
            os.close(fd)

        actual_digest = hashlib.sha256(data).hexdigest()
        if len(data) != record.byte_size or actual_digest != record.sha256_digest:
            raise SharedArtifactIntegrityError(
                "Snapshot bytes failed SHA-256 integrity verification."
            )
        return data

    @overload
    async def share_snapshot(
        self,
        *,
        project_id: str,
        target_assignment_id: str,
        source_origin: SourceOriginLike,
        target_origin: SourceOriginLike,
        source_path: Path | str,
        shared_by_actor_id: str,
        actor_kind: str = "owner",
        owner_authorized: bool = True,
        published: bool = True,
        source_entry_id: str | None = None,
        label: str = "",
        media_type: str | None = None,
        expires_at: datetime | None = None,
        ttl_seconds: float | None = None,
        allowed_source_roots: Sequence[Path | str] | None = None,
        source_workspace: Path | str | None = None,
        resource_policy: ResourceAccessPolicy | None = None,
        source_reader: SavedSourceReader | None = None,
        record_in_tx: None = None,
    ) -> SharedArtifactRecord:
        ...

    @overload
    async def share_snapshot(
        self,
        *,
        project_id: str,
        target_assignment_id: str,
        source_origin: SourceOriginLike,
        target_origin: SourceOriginLike,
        source_path: Path | str,
        shared_by_actor_id: str,
        actor_kind: str = "owner",
        owner_authorized: bool = True,
        published: bool = True,
        source_entry_id: str | None = None,
        label: str = "",
        media_type: str | None = None,
        expires_at: datetime | None = None,
        ttl_seconds: float | None = None,
        allowed_source_roots: Sequence[Path | str] | None = None,
        source_workspace: Path | str | None = None,
        resource_policy: ResourceAccessPolicy | None = None,
        source_reader: SavedSourceReader | None = None,
        record_in_tx: Callable[[sqlite3.Connection, SharedArtifactRecord], dict[str, Any]],
    ) -> dict[str, Any]:
        ...

    async def share_snapshot(
        self,
        *,
        project_id: str,
        target_assignment_id: str,
        source_origin: SourceOriginLike,
        target_origin: SourceOriginLike,
        source_path: Path | str,
        shared_by_actor_id: str,
        actor_kind: str = "owner",
        owner_authorized: bool = True,
        published: bool = True,
        source_entry_id: str | None = None,
        label: str = "",
        media_type: str | None = None,
        expires_at: datetime | None = None,
        ttl_seconds: float | None = None,
        allowed_source_roots: Sequence[Path | str] | None = None,
        source_workspace: Path | str | None = None,
        resource_policy: ResourceAccessPolicy | None = None,
        source_reader: SavedSourceReader | None = None,
        record_in_tx: Callable[[sqlite3.Connection, SharedArtifactRecord], dict[str, Any]] | None = None,
    ) -> SharedArtifactRecord | dict[str, Any]:
        """Create a snapshot, optionally committing its operation receipt in the same transaction.

        The hook runs after the insert. A body with ``replayed=True`` rolls back that
        insert and discards the new file, returning the original receipt body instead.
        Cancellation waits for preparation/commit before deciding whether to unlink.
        """
        if not owner_authorized or actor_kind != "owner":
            raise SharedArtifactAccessError("Only an authorized owner may share snapshots.")
        if not published:
            raise SharedArtifactAccessError("Only published source evidence may be shared.")
        if not shared_by_actor_id.strip():
            raise SharedArtifactValidationError("shared_by_actor_id must be non-empty.")

        validated_source_origin = SourceOrigin.from_origin(source_origin)
        validated_target_origin = SourceOrigin.from_origin(target_origin)

        if source_reader is not None:
            src_meta = await asyncio.to_thread(
                source_reader.read_saved_source_metadata, validated_source_origin.session_key
            )
            if src_meta is None or not validated_source_origin.same_origin(src_meta.state):
                raise SharedArtifactAccessError("Source session origin could not be verified.")
            tgt_meta = await asyncio.to_thread(
                source_reader.read_saved_source_metadata, validated_target_origin.session_key
            )
            if tgt_meta is None or not validated_target_origin.same_origin(tgt_meta.state):
                raise SharedArtifactAccessError("Target session origin could not be verified.")

        now = utc_now()
        if ttl_seconds is not None:
            if ttl_seconds <= 0:
                raise SharedArtifactValidationError("ttl_seconds must be positive.")
            resolved_expires = now + timedelta(seconds=ttl_seconds)
        elif expires_at is not None:
            resolved_expires = _normalize_utc(expires_at)
        elif self._retention.default_ttl_seconds is not None:
            resolved_expires = now + timedelta(seconds=self._retention.default_ttl_seconds)
        else:
            resolved_expires = None

        def _prepare_file() -> SharedArtifactRecord:
            checked_path = self._validate_source_path(
                source_path,
                allowed_source_roots=allowed_source_roots,
                source_workspace=source_workspace,
                resource_policy=resource_policy,
            )
            data = _open_regular_nofollow(checked_path, max_bytes=self._max_byte_size)
            resolved_media = (
                media_type.strip()
                if media_type and media_type.strip()
                else (mimetypes.guess_type(str(checked_path))[0] or "application/octet-stream")
            )
            artifact_id = _new_artifact_id()
            snapshot_path, digest = self._write_readonly_snapshot_sync(artifact_id, data)
            try:
                return SharedArtifactRecord(
                    id=artifact_id,
                    project_id=project_id,
                    target_assignment_id=target_assignment_id,
                    source_origin=validated_source_origin,
                    target_origin=validated_target_origin,
                    source_path=str(checked_path.resolve(strict=False)),
                    snapshot_path=str(snapshot_path),
                    sha256_digest=digest,
                    byte_size=len(data),
                    media_type=resolved_media,
                    label=label.strip() or Path(source_path).name,
                    shared_by_actor_id=shared_by_actor_id,
                    expires_at=resolved_expires,
                    created_at=now,
                )
            except BaseException:
                snapshot_path.unlink(missing_ok=True)
                raise

        record, cancellation = await _settle_snapshot_worker(
            asyncio.create_task(asyncio.to_thread(_prepare_file))
        )
        snapshot_path = Path(record.snapshot_path)
        if cancellation is not None:
            snapshot_path.unlink(missing_ok=True)
            raise cancellation

        def _persist(conn: sqlite3.Connection) -> SharedArtifactRecord | dict[str, Any]:
            proj_row = conn.execute(
                "SELECT archived FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
            if proj_row is None:
                raise RecordNotFoundError(f"Project {project_id!r} not found.")
            if bool(int(proj_row["archived"])):
                raise SharedArtifactAccessError(f"Project {project_id!r} is archived.")

            asg_row = conn.execute(
                "SELECT * FROM assignments WHERE id = ?", (target_assignment_id,)
            ).fetchone()
            if asg_row is None:
                raise RecordNotFoundError(
                    f"Target assignment {target_assignment_id!r} not found."
                )
            assignment = _decode_assignment_row(asg_row)
            if assignment.project_id != project_id:
                raise SharedArtifactAccessError(
                    "Target assignment belongs to a different project."
                )
            if not assignment.active:
                raise SharedArtifactAccessError(
                    "Target assignment is inactive and cannot receive shared snapshots."
                )
            if not assignment.origin.same_origin(validated_target_origin):
                raise SharedArtifactAccessError(
                    "Target assignment origin does not match target_origin."
                )

            if source_entry_id is not None:
                entry_row = conn.execute(
                    "SELECT project_id, payload_json FROM work_entries WHERE id = ?",
                    (source_entry_id,),
                ).fetchone()
                if entry_row is None:
                    raise SharedArtifactAccessError(
                        f"Published work entry {source_entry_id!r} not found."
                    )
                if str(entry_row["project_id"]) != project_id:
                    raise SharedArtifactAccessError(
                        "Published work entry belongs to a different project."
                    )

            conn.execute("SAVEPOINT snapshot_insert")
            conn.execute(
                """
                INSERT INTO shared_artifacts (
                    id, project_id, target_assignment_id,
                    source_store_identity, source_session_key, source_incarnation, source_generation,
                    target_store_identity, target_session_key, target_incarnation, target_generation,
                    source_path, snapshot_path, sha256_digest, byte_size,
                    media_type, label, shared_by_actor_id, status,
                    revoked_reason, expires_at, created_at, revoked_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.project_id,
                    record.target_assignment_id,
                    record.source_origin.store_identity,
                    record.source_origin.session_key,
                    record.source_origin.incarnation,
                    record.source_origin.generation,
                    record.target_origin.store_identity,
                    record.target_origin.session_key,
                    record.target_origin.incarnation,
                    record.target_origin.generation,
                    record.source_path,
                    record.snapshot_path,
                    record.sha256_digest,
                    record.byte_size,
                    record.media_type,
                    record.label,
                    record.shared_by_actor_id,
                    record.status,
                    record.revoked_reason,
                    record.expires_at.isoformat() if record.expires_at is not None else None,
                    record.created_at.isoformat(),
                    None,
                ),
            )
            result = record_in_tx(conn, record) if record_in_tx is not None else record
            if isinstance(result, dict) and result.get("replayed") is True:
                conn.execute("ROLLBACK TO snapshot_insert")
            conn.execute("RELEASE snapshot_insert")
            return result

        try:
            result, cancellation = await _settle_snapshot_worker(
                asyncio.create_task(self._store.run_write(_persist))
            )
        except BaseException:
            # The runner has finished and rolled back, so no row owns this file.
            snapshot_path.unlink(missing_ok=True)
            raise
        if isinstance(result, dict) and result.get("replayed") is True:
            snapshot_path.unlink(missing_ok=True)
        if cancellation is not None:
            # Successful commits retain their file even though the caller is cancelled.
            raise cancellation
        return result

    async def read_snapshot(
        self,
        artifact_id: str,
        *,
        reader_origin: SourceOriginLike,
        reader_assignment_id: str | None = None,
        expected_project_id: str | None = None,
        expected_digest: str | None = None,
        source_reader: SavedSourceReader | None = None,
        now: datetime | None = None,
    ) -> SharedSnapshotContent:
        """Re-verify assignment, origin, status, expiry, and SHA-256 digest on every read."""
        validated_reader = SourceOrigin.from_origin(reader_origin)
        current_time = _normalize_utc(now) if now is not None else utc_now()

        def _load_and_authorize(conn: sqlite3.Connection) -> SharedArtifactRecord:
            row = conn.execute(
                "SELECT * FROM shared_artifacts WHERE id = ?", (artifact_id,)
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Shared artifact {artifact_id!r} not found.")
            record = _row_to_artifact(row)

            if record.status != "active":
                raise SharedArtifactAccessError(
                    f"Shared artifact {artifact_id!r} is {record.status}."
                )
            if record.expires_at is not None and record.expires_at <= current_time:
                raise SharedArtifactAccessError(
                    f"Shared artifact {artifact_id!r} has expired."
                )

            asg_row = conn.execute(
                "SELECT * FROM assignments WHERE id = ?", (record.target_assignment_id,)
            ).fetchone()
            if asg_row is None:
                raise SharedArtifactAccessError("Target assignment no longer exists.")
            assignment = _decode_assignment_row(asg_row)

            if not assignment.active or assignment.project_id != record.project_id:
                raise SharedArtifactAccessError(
                    "Target assignment is inactive or mismatched."
                )
            if not assignment.origin.same_origin(record.target_origin):
                raise SharedArtifactAccessError(
                    "Target assignment origin no longer matches snapshot target origin."
                )
            if not record.target_origin.same_origin(validated_reader):
                raise SharedArtifactAccessError(
                    "Reader session origin is not authorized for this snapshot."
                )
            if (
                reader_assignment_id is not None
                and reader_assignment_id != record.target_assignment_id
            ):
                raise SharedArtifactAccessError(
                    "Reader assignment does not match the snapshot's target assignment."
                )
            if expected_project_id is not None and expected_project_id != record.project_id:
                raise SharedArtifactAccessError(
                    "Reader project does not match the snapshot's owning project."
                )
            if expected_digest is not None and expected_digest != record.sha256_digest:
                raise SharedArtifactIntegrityError(
                    "Expected SHA-256 digest does not match snapshot record."
                )
            return record

        record = await self._store.run_read(_load_and_authorize)

        if source_reader is not None:
            meta = await asyncio.to_thread(
                source_reader.read_saved_source_metadata, record.target_origin.session_key
            )
            if meta is None or not record.target_origin.same_origin(meta.state):
                raise SharedArtifactAccessError(
                    "Live target session origin no longer matches snapshot authorization."
                )

        data = await asyncio.to_thread(self._read_and_verify_snapshot_sync, record)
        return SharedSnapshotContent(
            record=record,
            data=data,
            sha256_digest=record.sha256_digest,
        )

    async def get_artifact(self, artifact_id: str) -> SharedArtifactRecord | None:
        """Fetch one shared artifact record by ID."""
        def _read(conn: sqlite3.Connection) -> SharedArtifactRecord | None:
            row = conn.execute(
                "SELECT * FROM shared_artifacts WHERE id = ?", (artifact_id,)
            ).fetchone()
            return _row_to_artifact(row) if row is not None else None

        return await self._store.run_read(_read)

    async def list_artifacts(
        self,
        *,
        project_id: str | None = None,
        target_assignment_id: str | None = None,
        include_inactive: bool = False,
    ) -> list[SharedArtifactRecord]:
        """List shared artifact records filtered by project, assignment, and status."""
        clauses: list[str] = []
        params: list[object] = []
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        if target_assignment_id is not None:
            clauses.append("target_assignment_id = ?")
            params.append(target_assignment_id)
        if not include_inactive:
            clauses.append("status = 'active'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM shared_artifacts {where} ORDER BY created_at ASC, id ASC"

        def _read(conn: sqlite3.Connection) -> list[SharedArtifactRecord]:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [_row_to_artifact(row) for row in rows]

        return await self._store.run_read(_read)

    async def revoke_artifact(
        self,
        artifact_id: str,
        *,
        reason: str = "revoked",
        now: datetime | None = None,
    ) -> SharedArtifactRecord:
        """Revoke one shared artifact by ID."""
        if not reason.strip():
            raise SharedArtifactValidationError("Revocation reason must be non-empty.")
        revoked_at = _normalize_utc(now) if now is not None else utc_now()

        def _revoke(conn: sqlite3.Connection) -> SharedArtifactRecord:
            row = conn.execute(
                "SELECT * FROM shared_artifacts WHERE id = ?", (artifact_id,)
            ).fetchone()
            if row is None:
                raise RecordNotFoundError(f"Shared artifact {artifact_id!r} not found.")
            current = _row_to_artifact(row)
            if current.status == "revoked":
                return current
            conn.execute(
                """
                UPDATE shared_artifacts
                SET status = 'revoked', revoked_reason = ?, revoked_at = ?
                WHERE id = ?
                """,
                (reason, revoked_at.isoformat(), artifact_id),
            )
            updated_row = conn.execute(
                "SELECT * FROM shared_artifacts WHERE id = ?", (artifact_id,)
            ).fetchone()
            assert updated_row is not None
            return _row_to_artifact(updated_row)

        return await self._store.run_write(_revoke)

    async def revoke_for_assignment(
        self,
        assignment_id: str,
        *,
        reason: str = "assignment_ended",
        now: datetime | None = None,
    ) -> list[SharedArtifactRecord]:
        """Revoke all active snapshots targeting ``assignment_id`` (e.g. on unlink)."""
        if not reason.strip():
            raise SharedArtifactValidationError("Revocation reason must be non-empty.")
        revoked_at = _normalize_utc(now) if now is not None else utc_now()

        def _revoke(conn: sqlite3.Connection) -> list[SharedArtifactRecord]:
            rows = conn.execute(
                """
                SELECT id FROM shared_artifacts
                WHERE target_assignment_id = ? AND status = 'active'
                ORDER BY created_at ASC, id ASC
                """,
                (assignment_id,),
            ).fetchall()
            if not rows:
                return []
            ids = [str(r["id"]) for r in rows]
            conn.execute(
                """
                UPDATE shared_artifacts
                SET status = 'revoked', revoked_reason = ?, revoked_at = ?
                WHERE target_assignment_id = ? AND status = 'active'
                """,
                (reason, revoked_at.isoformat(), assignment_id),
            )
            placeholders = ",".join("?" for _ in ids)
            updated = conn.execute(
                f"SELECT * FROM shared_artifacts WHERE id IN ({placeholders}) ORDER BY created_at ASC, id ASC",
                tuple(ids),
            ).fetchall()
            return [_row_to_artifact(r) for r in updated]

        return await self._store.run_write(_revoke)

    async def revoke_for_origin(
        self,
        origin: SourceOriginLike,
        *,
        reason: str = "origin_invalidated",
        include_source: bool = True,
        include_target: bool = True,
        match_session_key: bool = False,
        now: datetime | None = None,
    ) -> list[SharedArtifactRecord]:
        """Revoke active snapshots bound to ``origin`` (reset, deletion, or access loss)."""
        if not reason.strip():
            raise SharedArtifactValidationError("Revocation reason must be non-empty.")
        if not include_source and not include_target:
            return []
        validated = SourceOrigin.from_origin(origin)
        revoked_at = _normalize_utc(now) if now is not None else utc_now()

        predicates: list[str] = []
        params: list[object] = []
        if include_source:
            if match_session_key:
                predicates.append("(source_store_identity = ? AND source_session_key = ?)")
                params.extend((validated.store_identity, validated.session_key))
            else:
                predicates.append(
                    "(source_store_identity = ? AND source_session_key = ? "
                    "AND source_incarnation = ? AND source_generation = ?)"
                )
                params.extend(
                    (
                        validated.store_identity,
                        validated.session_key,
                        validated.incarnation,
                        validated.generation,
                    )
                )
        if include_target:
            if match_session_key:
                predicates.append("(target_store_identity = ? AND target_session_key = ?)")
                params.extend((validated.store_identity, validated.session_key))
            else:
                predicates.append(
                    "(target_store_identity = ? AND target_session_key = ? "
                    "AND target_incarnation = ? AND target_generation = ?)"
                )
                params.extend(
                    (
                        validated.store_identity,
                        validated.session_key,
                        validated.incarnation,
                        validated.generation,
                    )
                )

        where_origin = " OR ".join(predicates)

        def _revoke(conn: sqlite3.Connection) -> list[SharedArtifactRecord]:
            rows = conn.execute(
                f"""
                SELECT id FROM shared_artifacts
                WHERE status = 'active' AND ({where_origin})
                ORDER BY created_at ASC, id ASC
                """,
                tuple(params),
            ).fetchall()
            if not rows:
                return []
            ids = [str(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in ids)
            conn.execute(
                f"""
                UPDATE shared_artifacts
                SET status = 'revoked', revoked_reason = ?, revoked_at = ?
                WHERE id IN ({placeholders})
                """,
                (reason, revoked_at.isoformat(), *ids),
            )
            updated = conn.execute(
                f"SELECT * FROM shared_artifacts WHERE id IN ({placeholders}) ORDER BY created_at ASC, id ASC",
                tuple(ids),
            ).fetchall()
            return [_row_to_artifact(r) for r in updated]

        return await self._store.run_write(_revoke)

    async def delete_project_snapshots(self, paths: Sequence[str]) -> None:
        """Remove committed purge blobs, never following a snapshot symlink.

        Receipt paths are untrusted even on replay. Pin the validated directory
        with a no-follow fd on POSIX so replacement of its pathname cannot redirect
        unlink. A crash can replay this idempotently; retention also sweeps orphans.
        """
        def delete() -> None:
            # Do not recreate/chmod directories after the rows have disappeared.
            if self._snapshot_root.is_symlink():
                raise SharedArtifactIntegrityError("Snapshot storage directory cannot be a symlink.")
            root = self._snapshot_root.resolve(strict=False)
            for raw in paths:
                path = Path(raw)
                if path.parent != root or not _SNAPSHOT_FILE_NAME.fullmatch(path.name):
                    raise SharedArtifactIntegrityError("Invalid project snapshot cleanup path.")
            if os.name != "nt":
                flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                fd = os.open(root.anchor, flags)
                try:
                    # Pin every directory component, not only the final directory.
                    # A concurrent symlink replacement must fail, never redirect unlink.
                    for part in root.parts[1:]:
                        next_fd = os.open(part, flags, dir_fd=fd)
                        os.close(fd)
                        fd = next_fd
                    for raw in paths:
                        try:
                            os.unlink(Path(raw).name, dir_fd=fd)
                        except FileNotFoundError:
                            pass
                except FileNotFoundError:
                    pass  # A previous cleanup already removed the directory.
                finally:
                    os.close(fd)
            else:
                for raw in paths:
                    self._reject_symlinks_between(Path(root.anchor), root)
                    Path(raw).unlink(missing_ok=True)

        if paths:
            await asyncio.to_thread(delete)

    def _reconcile_snapshot_files_in_tx(
        self, conn: sqlite3.Connection, current_time: datetime
    ) -> int:
        """Repair crash leftovers while serializing against snapshot row commits."""
        root = self._ensure_snapshot_root_sync()
        rows = conn.execute("SELECT * FROM shared_artifacts").fetchall()
        known_paths: set[str] = set()
        for row in rows:
            record = _row_to_artifact(row)
            path = Path(record.snapshot_path)
            known_paths.add(str(path))
            if record.status != "active":
                continue
            available = False
            if ".." not in path.parts and path.parent == root:
                try:
                    available = stat.S_ISREG(path.lstat().st_mode)
                except FileNotFoundError:
                    pass
            if not available:
                conn.execute(
                    "UPDATE shared_artifacts SET status = 'revoked', "
                    "revoked_reason = 'snapshot_missing', revoked_at = ? "
                    "WHERE id = ? AND status = 'active'",
                    (current_time.isoformat(), record.id),
                )

        # A share writes its file before acquiring the DB transaction. Give those
        # files time to be registered; the scan never follows symlinks or descends.
        cutoff = current_time.timestamp() - _ORPHAN_GRACE_SECONDS
        deleted = 0
        with os.scandir(root) as entries:
            for entry in entries:
                if not _SNAPSHOT_FILE_NAME.fullmatch(entry.name) or entry.path in known_paths:
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode) or info.st_mtime > cutoff:
                        continue
                    Path(entry.path).unlink(missing_ok=True)
                    deleted += 1
                except FileNotFoundError:
                    # A cancelled share may already have removed its own file.
                    continue
        return deleted

    async def cleanup_expired_and_revoked(
        self,
        *,
        now: datetime | None = None,
        revoked_retention_seconds: float | None = None,
        expired_retention_seconds: float | None = None,
        delete_records: bool = False,
    ) -> int:
        """Reconcile crash leftovers, expire snapshots, and purge files past retention."""
        current_time = _normalize_utc(now) if now is not None else utc_now()
        revoked_ret = (
            self._retention.revoked_retention_seconds
            if revoked_retention_seconds is None
            else revoked_retention_seconds
        )
        expired_ret = (
            self._retention.expired_retention_seconds
            if expired_retention_seconds is None
            else expired_retention_seconds
        )
        if revoked_ret < 0 or expired_ret < 0:
            raise SharedArtifactValidationError("Retention seconds must be non-negative.")

        def _collect(conn: sqlite3.Connection) -> tuple[list[SharedArtifactRecord], int]:
            orphan_files_deleted = self._reconcile_snapshot_files_in_tx(conn, current_time)
            active_rows = conn.execute(
                "SELECT * FROM shared_artifacts WHERE status = 'active' AND expires_at IS NOT NULL"
            ).fetchall()
            for row in active_rows:
                record = _row_to_artifact(row)
                if record.expires_at is not None and record.expires_at <= current_time:
                    conn.execute(
                        "UPDATE shared_artifacts SET status = 'expired' WHERE id = ? AND status = 'active'",
                        (record.id,),
                    )

            inactive_rows = conn.execute(
                "SELECT * FROM shared_artifacts WHERE status IN ('revoked', 'expired')"
            ).fetchall()
            to_clean: list[SharedArtifactRecord] = []
            for row in inactive_rows:
                record = _row_to_artifact(row)
                if record.status == "revoked":
                    anchor = record.revoked_at or record.created_at
                    if anchor + timedelta(seconds=revoked_ret) <= current_time:
                        to_clean.append(record)
                elif record.status == "expired":
                    anchor = record.expires_at or record.created_at
                    if anchor + timedelta(seconds=expired_ret) <= current_time:
                        to_clean.append(record)

            if delete_records and to_clean:
                ids = [r.id for r in to_clean]
                placeholders = ",".join("?" for _ in ids)
                conn.execute(
                    f"DELETE FROM shared_artifacts WHERE id IN ({placeholders})",
                    tuple(ids),
                )
            return to_clean, orphan_files_deleted

        candidates, orphan_files_deleted = await self._store.run_write(_collect)

        def _delete_files() -> int:
            if not self._snapshot_root.exists():
                return 0
            root = self._ensure_snapshot_root_sync()
            deleted = 0
            for record in candidates:
                target = Path(record.snapshot_path)
                if ".." in target.parts or target.is_symlink():
                    continue
                if not is_path_within(target, root) or target.parent.resolve(strict=False) != root:
                    continue
                if target.exists():
                    target.unlink()
                    deleted += 1
            return deleted

        return orphan_files_deleted + await asyncio.to_thread(_delete_files)


__all__ = [
    "ArtifactStatus",
    "DEFAULT_MAX_SNAPSHOT_BYTES",
    "DEFAULT_SNAPSHOT_TTL_SECONDS",
    "SharedArtifactAccessError",
    "SharedArtifactError",
    "SharedArtifactIntegrityError",
    "SharedArtifactRecord",
    "SharedArtifactStore",
    "SharedArtifactValidationError",
    "SharedSnapshotContent",
    "SnapshotRetentionPolicy",
]
