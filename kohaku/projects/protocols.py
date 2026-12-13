"""Narrow runtime-reader protocols consumed by ``kohaku.projects`` projections.

Keeping these interfaces structural ensures ``kohaku.projects`` remains decoupled
from runtime implementation modules while matching WP-1 and WP-2 contracts exactly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, Protocol, runtime_checkable

from kohaku.projects.models import SourceOriginLike

SettledTurnDispositionLike = Literal["completed", "failed", "stopped", "interrupted"]
ApprovalKindLike = Literal["native", "external_harness", "delegated_child"]


@runtime_checkable
class SavedSourceStateLike(SourceOriginLike, Protocol):
    """Canonical source state fields available from non-creating metadata reads."""

    @property
    def revision(self) -> int: ...


@runtime_checkable
class SettledTurnSummaryLike(SourceOriginLike, Protocol):
    """Session-generic durable record of the latest settled root turn."""

    @property
    def turn_id(self) -> str | None: ...

    @property
    def run_id(self) -> str: ...

    @property
    def source_revision(self) -> int: ...

    @property
    def event_count(self) -> int: ...

    @property
    def settled_at(self) -> str: ...

    @property
    def disposition(self) -> SettledTurnDispositionLike: ...


@runtime_checkable
class SavedSourceMetadataLike(Protocol):
    """Detached browse metadata returned by a non-creating source reader."""

    @property
    def state(self) -> SavedSourceStateLike: ...

    @property
    def webui(self) -> bool: ...

    @property
    def workspace_scope(self) -> object: ...

    @property
    def workspace_scope_present(self) -> bool: ...

    @property
    def last_settled_turn(self) -> SettledTurnSummaryLike | None: ...

    @property
    def recovery_required(self) -> bool: ...

    @property
    def has_execution_lease(self) -> bool: ...


@runtime_checkable
class SavedSourceReader(Protocol):
    """Non-creating session source metadata reader (never calls get_or_create)."""

    def read_saved_source_metadata(self, key: str) -> SavedSourceMetadataLike | None: ...


@runtime_checkable
class RunStateReader(Protocol):
    """Read-only live run snapshot reader keyed by session key."""

    def snapshot(self, session_key: str) -> Mapping[str, object] | None: ...


@runtime_checkable
class PendingApprovalLike(Protocol):
    """Safe display and control-identity fields for one live pending runtime approval."""

    @property
    def approval_id(self) -> str: ...

    @property
    def control_session_key(self) -> str: ...

    @property
    def session_key(self) -> str: ...

    @property
    def session_incarnation(self) -> str | None: ...

    @property
    def run_id(self) -> str | None: ...

    @property
    def effect_id(self) -> str | None: ...

    @property
    def generation(self) -> int | None: ...

    @property
    def summary(self) -> str: ...

    @property
    def kind(self) -> ApprovalKindLike: ...

    @property
    def turn_id(self) -> str | None: ...

    @property
    def tool_name(self) -> str | None: ...

    @property
    def command(self) -> str | None: ...

    @property
    def save_exclusion_command(self) -> str | None: ...

    @property
    def child_id(self) -> str | None: ...


@runtime_checkable
class ApprovalsReader(Protocol):
    """Read-only pending approvals lookup keyed by authorized control session."""

    def pending_approvals_for_key(
        self, session_key: str
    ) -> Sequence[PendingApprovalLike]: ...


__all__ = [
    "ApprovalKindLike",
    "ApprovalsReader",
    "PendingApprovalLike",
    "RunStateReader",
    "SavedSourceMetadataLike",
    "SavedSourceReader",
    "SavedSourceStateLike",
    "SettledTurnDispositionLike",
    "SettledTurnSummaryLike",
]
