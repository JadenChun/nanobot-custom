"""Narrow runtime-reader protocols consumed by ``kohaku.projects`` projections.

Keeping these interfaces structural ensures ``kohaku.projects`` remains decoupled
from in-flight runtime changes in session storage, run direction, and approvals.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from kohaku.projects.models import SourceOriginLike


@runtime_checkable
class SavedSourceStateLike(SourceOriginLike, Protocol):
    """Canonical source state fields available from non-creating metadata reads."""

    @property
    def revision(self) -> int: ...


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
    """Safe display fields for one live pending runtime approval."""

    @property
    def approval_id(self) -> str: ...

    @property
    def session_key(self) -> str: ...

    @property
    def session_incarnation(self) -> str: ...

    @property
    def run_id(self) -> str: ...

    @property
    def runtime_generation(self) -> int: ...

    @property
    def tool_name(self) -> str: ...

    @property
    def reason(self) -> str: ...


@runtime_checkable
class ApprovalsReader(Protocol):
    """Read-only pending approvals lookup keyed by authorized control session."""

    def pending_for_control_session(
        self, control_session_key: str
    ) -> Sequence[PendingApprovalLike]: ...


__all__ = [
    "ApprovalsReader",
    "PendingApprovalLike",
    "RunStateReader",
    "SavedSourceMetadataLike",
    "SavedSourceReader",
    "SavedSourceStateLike",
]
