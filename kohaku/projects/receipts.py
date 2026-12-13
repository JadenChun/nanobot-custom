"""Idempotent operation receipts backed by Schema V2 ``operation_receipts``."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from kohaku.projects.models import SourceOrigin, SourceOriginLike, utc_now
from kohaku.projects.store import (
    RecordNotFoundError,
    SchemaMigrationError,
    WorkStore,
    WorkStoreError,
    WorkStoreInvariantError,
)

ReceiptStatus = Literal["committed", "rejected"]


class OperationPayloadConflictError(WorkStoreError):
    """Raised when an operation or tool execution key is replayed with changed content."""


def _require_non_empty(value: str, *, field_name: str) -> str:
    if not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _normalize_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _canonical_json_value(value: object) -> object:
    if isinstance(value, BaseModel):
        return _canonical_json_value(value.model_dump(mode="json"))
    if isinstance(value, datetime):
        return _normalize_utc(value).isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        mapping = cast(Mapping[object, object], value)
        return {
            str(key): _canonical_json_value(val)
            for key, val in sorted(mapping.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        sequence = cast(list[object] | tuple[object, ...], value)
        return [_canonical_json_value(item) for item in sequence]
    if isinstance(value, (set, frozenset)):
        items = cast(set[object] | frozenset[object], value)
        normalized = [_canonical_json_value(item) for item in items]
        return sorted(
            normalized,
            key=lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True),
        )
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported canonical digest value type: {type(value).__name__}")


def canonical_payload_digest(payload: object) -> str:
    """Compute a deterministic SHA-256 hex digest for a structured operation payload."""
    normalized = _canonical_json_value(payload)
    encoded = json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class OperationReceipt(BaseModel):
    """Durable idempotency receipt persisted in ``operation_receipts``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    operation_id: str
    operation_kind: str
    project_id: str | None = None
    actor_kind: str
    actor_id: str
    source_origin: SourceOrigin | None = None
    tool_execution_id: str | None = None
    payload_digest: str
    status: ReceiptStatus = "committed"
    entry_id: str | None = None
    result: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator(
        "operation_id",
        "operation_kind",
        "actor_kind",
        "actor_id",
        "payload_digest",
    )
    @classmethod
    def _validate_required_strings(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", None) or "field"
        return _require_non_empty(value, field_name=str(field_name))

    @field_validator("project_id", "tool_execution_id", "entry_id")
    @classmethod
    def _validate_optional_strings(cls, value: str | None, info: object) -> str | None:
        if value is None:
            return None
        field_name = getattr(info, "field_name", None) or "field"
        return _require_non_empty(value, field_name=str(field_name))

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @model_validator(mode="after")
    def _validate_tool_execution_scope(self) -> OperationReceipt:
        if self.tool_execution_id is not None and self.source_origin is None:
            raise ValueError("tool_execution_id requires a source_origin")
        return self


def _col_str(row: sqlite3.Row, key: str) -> str:
    value: object = row[key]
    if not isinstance(value, str):
        raise SchemaMigrationError(f"Expected string column {key!r}")
    return value


def _col_opt_str(row: sqlite3.Row, key: str) -> str | None:
    value: object = row[key]
    if value is None:
        return None
    if not isinstance(value, str):
        raise SchemaMigrationError(f"Expected nullable string column {key!r}")
    return value


def _col_opt_int(row: sqlite3.Row, key: str) -> int | None:
    value: object = row[key]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaMigrationError(f"Expected nullable integer column {key!r}")
    return value


def _parse_status(value: str) -> ReceiptStatus:
    if value == "committed":
        return "committed"
    if value == "rejected":
        return "rejected"
    raise SchemaMigrationError(f"Invalid receipt status {value!r}")


def _row_to_receipt(row: sqlite3.Row) -> OperationReceipt:
    store_id = _col_opt_str(row, "source_store_identity")
    session_key = _col_opt_str(row, "source_session_key")
    incarnation = _col_opt_str(row, "source_incarnation")
    generation = _col_opt_int(row, "source_generation")
    source_parts = (store_id, session_key, incarnation, generation)
    if all(part is None for part in source_parts):
        source_origin: SourceOrigin | None = None
    elif all(part is not None for part in source_parts):
        assert store_id is not None
        assert session_key is not None
        assert incarnation is not None
        assert generation is not None
        source_origin = SourceOrigin(
            store_identity=store_id,
            session_key=session_key,
            incarnation=incarnation,
            generation=generation,
        )
    else:
        raise SchemaMigrationError("Partial source_origin columns in operation_receipts")

    raw_result = json.loads(_col_str(row, "result_json"))
    if not isinstance(raw_result, dict):
        raise SchemaMigrationError("operation_receipts.result_json must decode to a JSON object")

    return OperationReceipt(
        operation_id=_col_str(row, "operation_id"),
        operation_kind=_col_str(row, "operation_kind"),
        project_id=_col_opt_str(row, "project_id"),
        actor_kind=_col_str(row, "actor_kind"),
        actor_id=_col_str(row, "actor_id"),
        source_origin=source_origin,
        tool_execution_id=_col_opt_str(row, "tool_execution_id"),
        payload_digest=_col_str(row, "payload_digest"),
        status=_parse_status(_col_str(row, "status")),
        entry_id=_col_opt_str(row, "entry_id"),
        result=cast(dict[str, Any], raw_result),
        created_at=datetime.fromisoformat(_col_str(row, "created_at")),
    )


def get_receipt_by_operation_id_in_tx(
    conn: sqlite3.Connection,
    operation_id: str,
) -> OperationReceipt | None:
    """Fetch an operation receipt by ``operation_id`` inside an active transaction."""
    cleaned_id = _require_non_empty(operation_id, field_name="operation_id")
    row = conn.execute(
        "SELECT * FROM operation_receipts WHERE operation_id = ?",
        (cleaned_id,),
    ).fetchone()
    return _row_to_receipt(row) if row is not None else None


def get_receipt_by_tool_execution_in_tx(
    conn: sqlite3.Connection,
    origin: SourceOriginLike,
    tool_execution_id: str,
) -> OperationReceipt | None:
    """Fetch a receipt by canonical ``(origin, tool_execution_id)`` inside a transaction."""
    validated_origin = SourceOrigin.from_origin(origin)
    cleaned_exec_id = _require_non_empty(tool_execution_id, field_name="tool_execution_id")
    row = conn.execute(
        """
        SELECT * FROM operation_receipts
        WHERE source_store_identity = ?
          AND source_session_key = ?
          AND source_incarnation = ?
          AND source_generation = ?
          AND tool_execution_id = ?
        """,
        (
            validated_origin.store_identity,
            validated_origin.session_key,
            validated_origin.incarnation,
            validated_origin.generation,
            cleaned_exec_id,
        ),
    ).fetchone()
    return _row_to_receipt(row) if row is not None else None


async def get_receipt_by_operation_id(
    store: WorkStore,
    operation_id: str,
) -> OperationReceipt | None:
    """Read an operation receipt by ``operation_id`` via ``WorkStore.run_read``."""
    return await store.run_read(
        lambda conn: get_receipt_by_operation_id_in_tx(conn, operation_id)
    )


async def get_receipt_by_tool_execution(
    store: WorkStore,
    origin: SourceOriginLike,
    tool_execution_id: str,
) -> OperationReceipt | None:
    """Read an operation receipt by ``(origin, tool_execution_id)`` via ``WorkStore.run_read``."""
    validated_origin = SourceOrigin.from_origin(origin)
    return await store.run_read(
        lambda conn: get_receipt_by_tool_execution_in_tx(
            conn,
            validated_origin,
            tool_execution_id,
        )
    )


def _assert_matching_replay(
    existing: OperationReceipt,
    *,
    operation_kind: str,
    actor_kind: str,
    actor_id: str,
    payload_digest: str,
    project_id: str | None,
    origin: SourceOrigin | None,
    tool_execution_id: str | None,
) -> OperationReceipt:
    if existing.payload_digest != payload_digest:
        raise OperationPayloadConflictError(
            f"Operation {existing.operation_id!r} was replayed with a modified payload"
        )
    if (
        existing.operation_kind != operation_kind
        or existing.actor_kind != actor_kind
        or existing.actor_id != actor_id
        or existing.project_id != project_id
    ):
        raise OperationPayloadConflictError(
            f"Operation {existing.operation_id!r} was replayed with mismatched scope or actor"
        )
    if origin is not None:
        if existing.source_origin is None or not origin.same_origin(existing.source_origin):
            raise OperationPayloadConflictError(
                f"Operation {existing.operation_id!r} was replayed from a different source origin"
            )
    if tool_execution_id is not None and existing.tool_execution_id != tool_execution_id:
        raise OperationPayloadConflictError(
            f"Operation {existing.operation_id!r} was replayed with a different tool_execution_id"
        )
    return existing


def find_replay_receipt_in_tx(
    conn: sqlite3.Connection,
    *,
    operation_id: str,
    operation_kind: str,
    actor_kind: str,
    actor_id: str,
    payload_digest: str,
    project_id: str | None = None,
    origin: SourceOriginLike | None = None,
    tool_execution_id: str | None = None,
) -> OperationReceipt | None:
    """Return a prior receipt if this operation/tool execution is an identical replay.

    Raises ``OperationPayloadConflictError`` when the same ``operation_id`` or
    ``(origin, tool_execution_id)`` is replayed with a different payload or scope.
    """
    validated_origin = SourceOrigin.from_origin(origin) if origin is not None else None
    if tool_execution_id is not None and validated_origin is None:
        raise WorkStoreInvariantError("tool_execution_id requires origin")

    by_op = get_receipt_by_operation_id_in_tx(conn, operation_id)
    by_exec = (
        get_receipt_by_tool_execution_in_tx(conn, validated_origin, tool_execution_id)
        if validated_origin is not None and tool_execution_id is not None
        else None
    )
    if by_op is not None and by_exec is not None and by_op.operation_id != by_exec.operation_id:
        raise OperationPayloadConflictError(
            f"operation_id {operation_id!r} conflicts with tool_execution_id {tool_execution_id!r}"
        )
    existing = by_op if by_op is not None else by_exec
    if existing is None:
        return None
    return _assert_matching_replay(
        existing,
        operation_kind=operation_kind,
        actor_kind=actor_kind,
        actor_id=actor_id,
        payload_digest=payload_digest,
        project_id=project_id,
        origin=validated_origin,
        tool_execution_id=tool_execution_id,
    )


def record_receipt_in_tx(
    conn: sqlite3.Connection,
    *,
    operation_id: str,
    operation_kind: str,
    actor_kind: str,
    actor_id: str,
    payload_digest: str,
    status: ReceiptStatus = "committed",
    project_id: str | None = None,
    origin: SourceOriginLike | None = None,
    tool_execution_id: str | None = None,
    entry_id: str | None = None,
    result: Mapping[str, Any] | None = None,
    created_at: datetime | None = None,
) -> OperationReceipt:
    """Atomically record an operation receipt or return an identical prior receipt.

    Must be called inside an active ``WorkStore.run_write(...)`` transaction so
    the domain write and its receipt commit or roll back together.
    """
    validated_origin = SourceOrigin.from_origin(origin) if origin is not None else None
    if tool_execution_id is not None and validated_origin is None:
        raise WorkStoreInvariantError("tool_execution_id requires origin")

    existing = find_replay_receipt_in_tx(
        conn,
        operation_id=operation_id,
        operation_kind=operation_kind,
        actor_kind=actor_kind,
        actor_id=actor_id,
        payload_digest=payload_digest,
        project_id=project_id,
        origin=validated_origin,
        tool_execution_id=tool_execution_id,
    )
    if existing is not None:
        return existing

    if project_id is not None:
        project_row = conn.execute(
            "SELECT 1 FROM projects WHERE id = ?",
            (project_id,),
        ).fetchone()
        if project_row is None:
            raise RecordNotFoundError(f"Project {project_id!r} not found")

    result_dict = dict(result) if result is not None else {}
    receipt = OperationReceipt(
        operation_id=operation_id,
        operation_kind=operation_kind,
        project_id=project_id,
        actor_kind=actor_kind,
        actor_id=actor_id,
        source_origin=validated_origin,
        tool_execution_id=tool_execution_id,
        payload_digest=payload_digest,
        status=status,
        entry_id=entry_id,
        result=result_dict,
        created_at=created_at or utc_now(),
    )
    result_json = json.dumps(
        _canonical_json_value(receipt.result),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    conn.execute(
        """
        INSERT INTO operation_receipts (
            operation_id, operation_kind, project_id, actor_kind, actor_id,
            source_store_identity, source_session_key, source_incarnation, source_generation,
            tool_execution_id, payload_digest, status, entry_id, result_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            receipt.operation_id,
            receipt.operation_kind,
            receipt.project_id,
            receipt.actor_kind,
            receipt.actor_id,
            receipt.source_origin.store_identity if receipt.source_origin is not None else None,
            receipt.source_origin.session_key if receipt.source_origin is not None else None,
            receipt.source_origin.incarnation if receipt.source_origin is not None else None,
            receipt.source_origin.generation if receipt.source_origin is not None else None,
            receipt.tool_execution_id,
            receipt.payload_digest,
            receipt.status,
            receipt.entry_id,
            result_json,
            receipt.created_at.isoformat(),
        ),
    )
    return receipt


__all__ = [
    "OperationPayloadConflictError",
    "OperationReceipt",
    "ReceiptStatus",
    "canonical_payload_digest",
    "find_replay_receipt_in_tx",
    "get_receipt_by_operation_id",
    "get_receipt_by_operation_id_in_tx",
    "get_receipt_by_tool_execution",
    "get_receipt_by_tool_execution_in_tx",
    "record_receipt_in_tx",
]
