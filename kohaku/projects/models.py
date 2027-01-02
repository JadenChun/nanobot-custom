"""Typed Increment-1 work records and source-origin identity for ``kohaku.projects``."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol, cast, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

WorkEntryKind = Literal["result", "note"]
# Keys saved by earlier versions in every work entry payload. They are no longer read.
_RETIRED_PAYLOAD_KEYS = frozenset(
    {"decision_refs", "needs_review", "question_status", "rationale", "resolved_by_entry_id"}
)


def _require_non_empty_str(value: str, *, field_name: str) -> str:
    if not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_non_negative_int(value: int, *, field_name: str) -> int:
    if isinstance(value, bool) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


def _require_positive_int(value: int, *, field_name: str) -> int:
    if isinstance(value, bool) or value < 1:
        raise ValueError(f"{field_name} must be a positive integer")
    return value


def _normalize_utc_datetime(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def utc_now() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc)


@runtime_checkable
class SourceOriginLike(Protocol):
    """Structural contract for any runtime source state carrying origin fields."""

    @property
    def store_identity(self) -> str: ...

    @property
    def session_key(self) -> str: ...

    @property
    def incarnation(self) -> str: ...

    @property
    def generation(self) -> int: ...


class SourceOrigin(BaseModel):
    """Validated canonical session origin identity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    store_identity: str
    session_key: str
    incarnation: str
    generation: int

    @field_validator("store_identity", "session_key", "incarnation")
    @classmethod
    def _validate_identity_part(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", None) or "field"
        return _require_non_empty_str(value, field_name=str(field_name))

    @field_validator("generation")
    @classmethod
    def _validate_generation(cls, value: int) -> int:
        return _require_non_negative_int(value, field_name="generation")

    def same_origin(self, other: SourceOriginLike) -> bool:
        """Return whether ``other`` shares the exact canonical session lifetime."""
        other_generation = other.generation
        if isinstance(other_generation, bool):
            return False
        return (
            self.store_identity,
            self.session_key,
            self.incarnation,
            self.generation,
        ) == (
            other.store_identity,
            other.session_key,
            other.incarnation,
            other_generation,
        )

    @classmethod
    def from_origin(cls, origin: SourceOriginLike) -> SourceOrigin:
        """Construct a validated ``SourceOrigin`` from a structural origin object."""
        if isinstance(origin, cls):
            return origin
        return cls(
            store_identity=origin.store_identity,
            session_key=origin.session_key,
            incarnation=origin.incarnation,
            generation=origin.generation,
        )


class ProjectRecord(BaseModel):
    """A durable project container with a primary folder and optional workspace references."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    purpose: str = ""
    primary_workspace: str | None = None
    workspace_refs: list[str] = Field(default_factory=list)
    archived: bool = False
    revision: int = 1
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @field_validator("id", "name")
    @classmethod
    def _validate_required_strings(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", None) or "field"
        return _require_non_empty_str(value, field_name=str(field_name))

    @field_validator("primary_workspace")
    @classmethod
    def _validate_primary_workspace(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty_str(value, field_name="primary_workspace")

    @field_validator("workspace_refs")
    @classmethod
    def _validate_workspace_refs(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            ref = _require_non_empty_str(item, field_name="workspace_refs[]")
            if ref not in seen:
                seen.add(ref)
                cleaned.append(ref)
        return cleaned

    @model_validator(mode="after")
    def _ensure_primary_in_refs(self) -> ProjectRecord:
        if self.primary_workspace is not None and self.primary_workspace not in self.workspace_refs:
            object.__setattr__(
                self, "workspace_refs", [self.primary_workspace, *self.workspace_refs]
            )
        return self

    @property
    def resolved_primary_workspace(self) -> str | None:
        """Return the unambiguous primary folder, never inferring from multi-ref list order."""
        if self.primary_workspace is not None:
            return self.primary_workspace
        if len(self.workspace_refs) == 1:
            return self.workspace_refs[0]
        return None

    @property
    def reference_workspaces(self) -> list[str]:
        """Return additional non-primary project folder references."""
        primary = self.resolved_primary_workspace
        return [ref for ref in self.workspace_refs if ref != primary]

    def resolve_root_for_path(self, active_path: Path) -> Path | None:
        """Return the matching project root for ``active_path``, preferring primary workspace."""
        target = active_path.expanduser().resolve(strict=False)
        primary = self.resolved_primary_workspace
        if primary is not None:
            primary_path = Path(primary).expanduser().resolve(strict=False)
            if target.is_relative_to(primary_path):
                return primary_path
        matches: list[Path] = []
        for ref in self.workspace_refs:
            ref_path = Path(ref).expanduser().resolve(strict=False)
            if target.is_relative_to(ref_path):
                matches.append(ref_path)
        if not matches:
            return None
        matches.sort(key=lambda item: len(item.parts), reverse=True)
        return matches[0]

    @field_validator("revision")
    @classmethod
    def _validate_revision(cls, value: int) -> int:
        return _require_positive_int(value, field_name="revision")

    @field_validator("created_at", "updated_at")
    @classmethod
    def _validate_timestamps(cls, value: datetime) -> datetime:
        return _normalize_utc_datetime(value)


class AssignmentRecord(BaseModel):
    """A dated link from one canonical session origin to a project."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    # None for a chat that does not belong to a Project.
    project_id: str | None
    role: str
    origin: SourceOrigin
    started_source_revision: int = 0
    ended_source_revision: int | None = None
    active: bool = True
    revision: int = 1
    started_at: datetime = Field(default_factory=utc_now)
    ended_at: datetime | None = None
    # Hidden from the Board's session list; the link itself stays active.
    archived_at: datetime | None = None

    @field_validator("id", "role")
    @classmethod
    def _validate_required_strings(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", None) or "field"
        return _require_non_empty_str(value, field_name=str(field_name))

    @field_validator("started_source_revision")
    @classmethod
    def _validate_started_rev(cls, value: int) -> int:
        return _require_non_negative_int(value, field_name="started_source_revision")

    @field_validator("project_id")
    @classmethod
    def _validate_project_id(cls, value: str | None) -> str | None:
        return None if value is None else _require_non_empty_str(value, field_name="project_id")

    @field_validator("ended_source_revision")
    @classmethod
    def _validate_ended_rev(cls, value: int | None) -> int | None:
        if value is None:
            return None
        return _require_non_negative_int(value, field_name="ended_source_revision")

    @field_validator("revision")
    @classmethod
    def _validate_revision(cls, value: int) -> int:
        return _require_positive_int(value, field_name="revision")

    @field_validator("started_at")
    @classmethod
    def _validate_started_at(cls, value: datetime) -> datetime:
        return _normalize_utc_datetime(value)

    @field_validator("ended_at", "archived_at")
    @classmethod
    def _validate_ended_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _normalize_utc_datetime(value)

    @model_validator(mode="after")
    def _validate_lifecycle_consistency(self) -> AssignmentRecord:
        if self.active:
            if self.ended_at is not None or self.ended_source_revision is not None:
                raise ValueError("active assignment cannot have ended_at or ended_source_revision")
        elif self.ended_at is None:
            raise ValueError("inactive assignment must record ended_at")
        if (
            self.ended_source_revision is not None
            and self.ended_source_revision < self.started_source_revision
        ):
            raise ValueError("ended_source_revision cannot precede started_source_revision")
        return self


class WorkEntryPayload(BaseModel):
    """Typed payload for a result or note work entry."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    summary: str = ""
    next_action: str | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    source_origin: SourceOrigin | None = None
    source_turn_id: str | None = None
    source_run_id: str | None = None
    source_revision: int | None = None
    covers_turn: bool = False
    external_wait: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _drop_retired_keys(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        values = cast(dict[str, object], data)
        return {key: value for key, value in values.items() if key not in _RETIRED_PAYLOAD_KEYS}

    @field_validator("evidence_refs")
    @classmethod
    def _validate_refs(cls, value: list[str], info: object) -> list[str]:
        field_name = getattr(info, "field_name", None) or "refs"
        return [_require_non_empty_str(item, field_name=f"{field_name}[]") for item in value]

    @field_validator("source_turn_id", "source_run_id")
    @classmethod
    def _validate_optional_ids(cls, value: str | None, info: object) -> str | None:
        if value is None:
            return None
        field_name = getattr(info, "field_name", None) or "field"
        return _require_non_empty_str(value, field_name=str(field_name))

    @field_validator("source_revision")
    @classmethod
    def _validate_source_revision(cls, value: int | None) -> int | None:
        if value is None:
            return None
        return _require_non_negative_int(value, field_name="source_revision")


class WorkEntryRecord(BaseModel):
    """An attributed progress report or note."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    project_id: str | None
    assignment_id: str | None = None
    kind: WorkEntryKind
    actor_kind: str
    actor_id: str
    operation_id: str | None = None
    subject: str | None = None
    prior_entry_id: str | None = None
    revision: int = 1
    payload: WorkEntryPayload
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("id", "actor_kind", "actor_id")
    @classmethod
    def _validate_required_strings(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", None) or "field"
        return _require_non_empty_str(value, field_name=str(field_name))

    @field_validator("project_id", "assignment_id", "operation_id", "subject", "prior_entry_id")
    @classmethod
    def _validate_optional_strings(cls, value: str | None, info: object) -> str | None:
        if value is None:
            return None
        field_name = getattr(info, "field_name", None) or "field"
        return _require_non_empty_str(value, field_name=str(field_name))

    @field_validator("revision")
    @classmethod
    def _validate_revision(cls, value: int) -> int:
        return _require_positive_int(value, field_name="revision")

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: datetime) -> datetime:
        return _normalize_utc_datetime(value)


__all__ = [
    "AssignmentRecord",
    "ProjectRecord",
    "SourceOrigin",
    "SourceOriginLike",
    "WorkEntryKind",
    "WorkEntryPayload",
    "WorkEntryRecord",
    "utc_now",
]
