"""Workspace access scope and sandbox capability helpers."""

from __future__ import annotations

import os
from contextvars import ContextVar, Token
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, cast

if TYPE_CHECKING:
    from kohaku.security.desktop_permissions import (
        DesktopPermissionOwner,
        WorkspaceFullAccessReference,
        WorkspaceTaskAccessReference,
    )

WorkspaceAccessMode = Literal["restricted", "full"]
WORKSPACE_SCOPE_METADATA_KEY = "workspace_scope"
_ACCESS_MODES = {"restricted", "full"}

_TRUE_VALUES = {"1", "true", "yes", "on", "enabled"}
_FALSE_VALUES = {"0", "false", "no", "off", "disabled", ""}
_PROVIDER_LABELS = {
    "none": "None",
    "unknown": "Unknown system sandbox",
    "macos_app_sandbox": "macOS App Sandbox",
    "bwrap": "Bubblewrap",
}

@dataclass
class WorkspaceFocusCell:
    """Mutable focus owned by one active run and shared with child tool tasks."""

    scope: WorkspaceScope
    permission_owner: "DesktopPermissionOwner | None" = None
    task_reference: "WorkspaceTaskAccessReference | None" = None
    full_reference: "WorkspaceFullAccessReference | None" = None

    def replace(self, scope: WorkspaceScope) -> None:
        self.scope = scope


_CURRENT_WORKSPACE_FOCUS: ContextVar["WorkspaceFocusCell | None"] = ContextVar(
    "nanobot_workspace_scope",
    default=None,
)


class WorkspaceScopeError(ValueError):
    """Raised when a requested WebUI workspace scope is invalid."""

    status = 400

    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


@dataclass(frozen=True)
class WorkspaceSandboxStatus:
    """Resolved workspace sandbox state for runtime display and tooling."""

    restrict_to_workspace: bool
    workspace_root: str
    level: str
    enforced: bool
    provider: str
    provider_label: str
    summary: str

    def as_dict(self) -> dict[str, object]:
        return {
            "restrict_to_workspace": self.restrict_to_workspace,
            "workspace_root": self.workspace_root,
            "level": self.level,
            "enforced": self.enforced,
            "provider": self.provider,
            "provider_label": self.provider_label,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class WorkspaceScope:
    """Effective project root and access mode for one agent turn."""

    project_path: Path
    access_mode: WorkspaceAccessMode
    restrict_to_workspace: bool
    sandbox_status: WorkspaceSandboxStatus
    source_channel: str | None = None
    selection_source: Literal["user", "tool"] = "user"
    project_root: Path | None = None

    @property
    def project_name(self) -> str:
        return self.project_path.name or str(self.project_path)

    def metadata(self) -> dict[str, str]:
        data = {
            "project_path": str(self.project_path),
            "access_mode": self.access_mode,
        }
        if self.selection_source == "tool":
            data["selection_source"] = "tool"
        if self.project_root is not None and self.project_root != self.project_path:
            data["project_root"] = str(self.project_root)
        return data

    def payload(self) -> dict[str, Any]:
        return {
            **self.metadata(),
            "project_name": self.project_name,
            "restrict_to_workspace": self.restrict_to_workspace,
            "sandbox_status": self.sandbox_status.as_dict(),
        }


@dataclass(frozen=True)
class ToolWorkspace:
    """Workspace policy resolved for a tool call."""

    project_path: Path | None
    restrict_to_workspace: bool
    scope: WorkspaceScope | None = None

    @property
    def allowed_root(self) -> Path | None:
        if self.restrict_to_workspace and self.project_path is not None:
            return self.project_path
        return None


@dataclass(frozen=True)
class WorkspaceScopeResolver:
    """Resolve the effective workspace scope at an agent turn boundary."""

    default_workspace: str | Path
    default_restrict_to_workspace: bool
    scoped_channel: str = "websocket"
    allow_missing_persisted: bool = False
    managed_state: Callable[[], bool] | None = None

    @property
    def sandbox_status(self) -> WorkspaceSandboxStatus:
        return self.default().sandbox_status

    def default(self) -> WorkspaceScope:
        return default_workspace_scope(
            self.default_workspace,
            self.default_restrict_to_workspace,
        )

    def for_message(
        self,
        msg: Any,
        session_metadata: Any,
    ) -> WorkspaceScope:
        return self.for_turn(
            channel=getattr(msg, "channel", None),
            message_metadata=getattr(msg, "metadata", None),
            session_metadata=session_metadata,
        )

    def for_turn(
        self,
        *,
        channel: str | None,
        message_metadata: Any,
        session_metadata: Any,
    ) -> WorkspaceScope:
        if channel != self.scoped_channel:
            return self.default()
        return resolve_effective_workspace_scope(
            message_metadata=message_metadata,
            session_metadata=session_metadata,
            default_workspace=self.default_workspace,
            default_restrict_to_workspace=self.default_restrict_to_workspace,
            source_channel=channel,
            allow_missing_persisted=(
                self.allow_missing_persisted
                or bool(self.managed_state and self.managed_state())
            ),
        )

    def persist_message_scope(self, session: Any, msg: Any) -> None:
        if getattr(msg, "channel", None) != self.scoped_channel:
            return
        metadata = getattr(msg, "metadata", None)
        if not isinstance(metadata, dict):
            return
        metadata_data = cast(dict[str, Any], metadata)
        raw = metadata_data.get(WORKSPACE_SCOPE_METADATA_KEY)
        if not isinstance(raw, dict):
            return
        raw_scope = cast(dict[str, Any], raw)
        existing_raw = session.metadata.get(WORKSPACE_SCOPE_METADATA_KEY)
        if isinstance(existing_raw, dict) and getattr(msg, "workspace_scope", None) is None:
            existing_path = cast(dict[str, Any], existing_raw).get("project_path")
            incoming_path = raw_scope.get("project_path") or raw_scope.get("path")
            if (
                isinstance(existing_path, str)
                and existing_path
                and isinstance(incoming_path, str)
                and incoming_path != existing_path
            ):
                # Do not let stale message-level metadata replace a saved chat folder.
                return
        session.metadata[WORKSPACE_SCOPE_METADATA_KEY] = dict(raw_scope)


def workspace_sandbox_status(
    *,
    restrict_to_workspace: bool,
    workspace: str | Path,
    environ: dict[str, str] | None = None,
    preserve_workspace_identity: bool = False,
) -> WorkspaceSandboxStatus:
    """Return how workspace restriction is enforced in the current host."""

    workspace_path = Path(workspace).expanduser()
    workspace_root = str(
        Path(os.path.abspath(workspace_path))
        if preserve_workspace_identity
        else workspace_path.resolve(strict=False)
    )
    provider = _env_system_provider(environ)
    if not restrict_to_workspace:
        return WorkspaceSandboxStatus(
            restrict_to_workspace=False,
            workspace_root=workspace_root,
            level="off",
            enforced=False,
            provider="none",
            provider_label=_provider_label("none"),
            summary="Workspace restriction is disabled.",
        )

    if provider:
        label = _provider_label(provider)
        return WorkspaceSandboxStatus(
            restrict_to_workspace=True,
            workspace_root=workspace_root,
            level="system",
            enforced=True,
            provider=provider,
            provider_label=label,
            summary=f"Workspace restriction is system-enforced by {label}.",
        )

    return WorkspaceSandboxStatus(
        restrict_to_workspace=True,
        workspace_root=workspace_root,
        level="application",
        enforced=False,
        provider="none",
        provider_label=_provider_label("none"),
        summary="Workspace restriction uses nanobot application-level guards.",
    )


def default_access_mode(restrict_to_workspace: bool) -> WorkspaceAccessMode:
    return "restricted" if restrict_to_workspace else "full"


def build_workspace_scope(
    project_path: str | Path,
    access_mode: str,
    *,
    source_channel: str | None = None,
    selection_source: Literal["user", "tool"] = "user",
    preserve_path_identity: bool = False,
    project_root: str | Path | None = None,
) -> WorkspaceScope:
    mode = _normalize_access_mode(access_mode)
    project = Path(project_path).expanduser()
    root = (
        Path(os.path.abspath(project))
        if preserve_path_identity
        else project.resolve(strict=False)
    )
    resolved_project_root: Path | None = None
    if project_root is not None:
        raw_root = Path(project_root).expanduser()
        candidate_root = (
            Path(os.path.abspath(raw_root))
            if preserve_path_identity
            else raw_root.resolve(strict=False)
        )
        if candidate_root != root and root.is_relative_to(candidate_root):
            resolved_project_root = candidate_root
    restrict = mode == "restricted"
    return WorkspaceScope(
        project_path=root,
        access_mode=mode,
        restrict_to_workspace=restrict,
        sandbox_status=workspace_sandbox_status(
            restrict_to_workspace=restrict,
            workspace=root,
            preserve_workspace_identity=preserve_path_identity,
        ),
        source_channel=source_channel,
        selection_source=selection_source,
        project_root=resolved_project_root,
    )


def default_workspace_scope(
    workspace: str | Path,
    restrict_to_workspace: bool,
    *,
    source_channel: str | None = None,
) -> WorkspaceScope:
    return build_workspace_scope(
        workspace,
        default_access_mode(restrict_to_workspace),
        source_channel=source_channel,
    )


def validate_workspace_scope_payload(
    raw: Any,
    *,
    default_workspace: str | Path,
    default_restrict_to_workspace: bool,
    source_channel: str | None = None,
    allow_missing: bool = False,
    preserve_path_identity: bool = False,
) -> WorkspaceScope:
    """Validate a client-requested workspace scope."""
    if raw is None:
        return default_workspace_scope(
            default_workspace,
            default_restrict_to_workspace,
            source_channel=source_channel,
        )
    if not isinstance(raw, dict):
        raise WorkspaceScopeError("workspace_scope must be an object")
    scope_data = cast(dict[str, Any], raw)

    raw_path = scope_data.get("project_path") or scope_data.get("path")
    if raw_path is None or raw_path == "":
        raw_path = str(Path(default_workspace).expanduser().resolve(strict=False))
    if not isinstance(raw_path, str):
        raise WorkspaceScopeError("project_path must be a string")
    if "\0" in raw_path:
        raise WorkspaceScopeError("project_path contains invalid characters")

    project = Path(raw_path).expanduser()
    if not project.is_absolute():
        raise WorkspaceScopeError("project_path must be absolute")
    project = (
        Path(os.path.abspath(project))
        if preserve_path_identity
        else project.resolve(strict=False)
    )
    if not allow_missing and not project.is_dir():
        raise WorkspaceScopeError("project_path must be an existing directory")

    raw_root = scope_data.get("project_root")
    validated_project_root: Path | None = None
    if raw_root is not None and raw_root != "":
        if not isinstance(raw_root, str):
            raise WorkspaceScopeError("project_root must be a string")
        if "\0" in raw_root:
            raise WorkspaceScopeError("project_root contains invalid characters")
        root_candidate = Path(raw_root).expanduser()
        if not root_candidate.is_absolute():
            raise WorkspaceScopeError("project_root must be absolute")
        root_candidate = (
            Path(os.path.abspath(root_candidate))
            if preserve_path_identity
            else root_candidate.resolve(strict=False)
        )
        if not project.is_relative_to(root_candidate):
            raise WorkspaceScopeError("project_root must contain project_path")
        if not allow_missing and not root_candidate.is_dir():
            raise WorkspaceScopeError("project_root must be an existing directory")
        if root_candidate != project:
            validated_project_root = root_candidate

    raw_mode = scope_data.get("access_mode")
    if raw_mode is None:
        raw_mode = default_access_mode(default_restrict_to_workspace)
    if not isinstance(raw_mode, str):
        raise WorkspaceScopeError("access_mode must be a string")
    raw_source = scope_data.get("selection_source")
    selection_source: Literal["user", "tool"] = "tool" if raw_source == "tool" else "user"
    return build_workspace_scope(
        project,
        raw_mode,
        source_channel=source_channel,
        selection_source=selection_source,
        preserve_path_identity=preserve_path_identity,
        project_root=validated_project_root,
    )


def workspace_scope_from_metadata(
    metadata: Any,
    *,
    default_workspace: str | Path,
    default_restrict_to_workspace: bool,
    source_channel: str | None = None,
    allow_missing_persisted: bool = False,
) -> WorkspaceScope:
    """Resolve persisted metadata, falling back safely for old or stale sessions."""
    if not isinstance(metadata, dict):
        return default_workspace_scope(
            default_workspace,
            default_restrict_to_workspace,
            source_channel=source_channel,
        )
    try:
        metadata_data = cast(dict[str, Any], metadata)
        return validate_workspace_scope_payload(
            metadata_data.get(WORKSPACE_SCOPE_METADATA_KEY),
            default_workspace=default_workspace,
            default_restrict_to_workspace=default_restrict_to_workspace,
            source_channel=source_channel,
            allow_missing=allow_missing_persisted,
            preserve_path_identity=allow_missing_persisted,
        )
    except WorkspaceScopeError:
        return default_workspace_scope(
            default_workspace,
            default_restrict_to_workspace,
            source_channel=source_channel,
        )


def resolve_effective_workspace_scope(
    *,
    message_metadata: Any,
    session_metadata: Any,
    default_workspace: str | Path,
    default_restrict_to_workspace: bool,
    source_channel: str | None = None,
    allow_missing_persisted: bool = False,
) -> WorkspaceScope:
    has_session_scope = (
        isinstance(session_metadata, dict)
        and WORKSPACE_SCOPE_METADATA_KEY in session_metadata
        and isinstance(cast(dict[str, Any], session_metadata).get(WORKSPACE_SCOPE_METADATA_KEY), dict)
    )
    if isinstance(message_metadata, dict) and WORKSPACE_SCOPE_METADATA_KEY in message_metadata:
        message_metadata_data = cast(dict[str, Any], message_metadata)
        msg_scope = workspace_scope_from_metadata(
            message_metadata_data,
            default_workspace=default_workspace,
            default_restrict_to_workspace=default_restrict_to_workspace,
            source_channel=source_channel,
            allow_missing_persisted=allow_missing_persisted,
        )
        if has_session_scope:
            session_scope = workspace_scope_from_metadata(
                session_metadata,
                default_workspace=default_workspace,
                default_restrict_to_workspace=default_restrict_to_workspace,
                source_channel=source_channel,
                allow_missing_persisted=allow_missing_persisted,
            )
            if msg_scope.project_path != session_scope.project_path:
                # Retain the saved session folder; stale message metadata cannot reset it.
                return session_scope
        return msg_scope
    return workspace_scope_from_metadata(
        session_metadata,
        default_workspace=default_workspace,
        default_restrict_to_workspace=default_restrict_to_workspace,
        source_channel=source_channel,
        allow_missing_persisted=allow_missing_persisted,
    )


def bind_workspace_scope(
    scope: WorkspaceScope,
    *,
    permission_owner: "DesktopPermissionOwner | None" = None,
    task_reference: "WorkspaceTaskAccessReference | None" = None,
    full_reference: "WorkspaceFullAccessReference | None" = None,
) -> Token[WorkspaceFocusCell | None]:
    """Bind a fresh run-local cell while preserving the legacy value API."""
    return bind_workspace_focus(WorkspaceFocusCell(
        scope,
        permission_owner=permission_owner,
        task_reference=task_reference,
        full_reference=full_reference,
    ))


def bind_workspace_focus(cell: WorkspaceFocusCell) -> Token[WorkspaceFocusCell | None]:
    """Bind an existing run-local focus cell for execution and child tool tasks."""
    return _CURRENT_WORKSPACE_FOCUS.set(cell)


def reset_workspace_scope(token: Token[WorkspaceFocusCell | None]) -> None:
    _CURRENT_WORKSPACE_FOCUS.reset(token)


def current_workspace_focus() -> WorkspaceFocusCell | None:
    """Return the mutable cell owned by the current run, if one is bound."""
    return _CURRENT_WORKSPACE_FOCUS.get()


def current_full_access() -> tuple[DesktopPermissionOwner, WorkspaceFullAccessReference] | None:
    """Return the owner and live Full access grant for this run."""
    focus = current_workspace_focus()
    if focus is not None and (owner := focus.permission_owner) is not None:
        reference = focus.full_reference
        if reference is not None and owner.is_current_full_reference(reference):
            return owner, reference
    return None


def current_workspace_scope() -> WorkspaceScope | None:
    focus = current_workspace_focus()
    return focus.scope if focus is not None else None


def current_tool_workspace(
    default_workspace: str | Path | None,
    *,
    restrict_to_workspace: bool = False,
    sandbox_restricts_workspace: bool = False,
) -> ToolWorkspace:
    """Return the workspace/access policy for the current tool call."""

    scope = current_workspace_scope()
    project_path = (
        scope.project_path
        if scope is not None
        else Path(default_workspace).expanduser() if default_workspace is not None else None
    )
    restrict = (
        scope.restrict_to_workspace
        if scope is not None
        else bool(restrict_to_workspace)
    ) or sandbox_restricts_workspace
    return ToolWorkspace(
        project_path=project_path,
        restrict_to_workspace=restrict,
        scope=scope,
    )


def current_scope_allows_loopback(*, enabled: bool, allow_sandbox: bool = False) -> bool:
    """Return True when the current WebUI turn may touch literal loopback URLs."""

    scope = current_workspace_scope()
    if not enabled or scope is None or scope.source_channel != "websocket":
        return False
    if scope.access_mode == "full" and not scope.restrict_to_workspace:
        return True
    return bool(allow_sandbox and scope.access_mode == "restricted")


def _env_system_provider(environ: dict[str, str] | None = None) -> str | None:
    env = environ if environ is not None else os.environ
    explicit_provider = env.get("KOHAKU_WORKSPACE_SANDBOX_PROVIDER")
    enforced = env.get("KOHAKU_WORKSPACE_SANDBOX_ENFORCED")
    compatibility = env.get("KOHAKU_SANDBOX_ENFORCED")

    marker = enforced if enforced is not None else compatibility
    if marker is None:
        return None

    normalized_marker = marker.strip().lower()
    if normalized_marker in _FALSE_VALUES:
        return None
    if normalized_marker in _TRUE_VALUES:
        return _normalize_provider(explicit_provider)
    return _normalize_provider(marker)


def _normalize_provider(value: str | None) -> str:
    if not value:
        return "unknown"
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    return normalized or "unknown"


def _provider_label(provider: str) -> str:
    if provider in _PROVIDER_LABELS:
        return _PROVIDER_LABELS[provider]
    return provider.replace("_", " ").title()


def _normalize_access_mode(value: str) -> WorkspaceAccessMode:
    mode = value.strip().lower().replace("_", "-")
    if mode == "restrict":
        mode = "restricted"
    if mode == "full-access":
        mode = "full"
    if mode not in _ACCESS_MODES:
        raise WorkspaceScopeError("access_mode must be restricted or full")
    return mode  # type: ignore[return-value]
