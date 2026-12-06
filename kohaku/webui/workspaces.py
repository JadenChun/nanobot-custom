"""Persisted WebUI project workspace state."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, TypedDict, cast

from loguru import logger

from kohaku.config.paths import get_webui_dir
from kohaku.context_repo.catalog import RepositoryCatalog, RepositoryEntry
from kohaku.context_repo.discovery import EffectiveWorkspaceAccess, RepositoryDiscoveryPayload
from kohaku.context_repo.manager import ContextRepoManager
from kohaku.context_repo.policy import ResourceAccessPolicy
from kohaku.security.desktop_permissions import (
    SESSION_PERMISSION_MODE_METADATA_KEY,
    DesktopPermissionOwner,
    PermissionFullUnavailableReason,
    PermissionMode,
    PermissionSourceBinding,
    PersistedSessionPermissionMode,
    WorkspaceFullAccessReference,
    WorkspacePermissionConflictError,
    WorkspacePermissionProjection,
    WorkspacePermissionReference,
    WorkspacePermissionUnavailableError,
    build_persisted_permission_mode,
    is_temporary_source_binding,
    permission_source_token,
    persisted_permission_mode_from_metadata,
)
from kohaku.security.folder_grants import (
    FolderFileAccess,
    FolderGrantInput,
    FolderGrantSnapshot,
    FolderGrantStore,
    FolderGrantsUnavailableError,
    FolderGrantUpsertResult,
)
from kohaku.security.workspace_access import (
    WORKSPACE_SCOPE_METADATA_KEY,
    WorkspaceScope,
    WorkspaceScopeError,
    build_workspace_scope,
    validate_workspace_scope_payload,
)
from kohaku.session.harness_binding import SessionHarnessBinding, external_binding
from kohaku.session.workspace_focus import WorkspaceFocusOwner
from kohaku.webui.session_identity import webui_session_key

if TYPE_CHECKING:
    from kohaku.session.manager import SessionManager
    from kohaku.session.source_store import SavedSourceMetadata, SourceSnapshot

from kohaku.workspace_access_recovery import (
    WorkspaceModeActionResult,
    WorkspaceModeConflict,
    WorkspaceModeConflictErrorPayload,
    WorkspaceSandboxPayload,
    WorkspaceScopePayload,
)

WEBUI_WORKSPACE_STATE_SCHEMA_VERSION = 2
_MAX_STATE_FILE_BYTES = 128 * 1024
_DEFAULT_ACCESS_MODES = {"default", "full"}
_LEGACY_RESTRICTED_DEFAULT_ACCESS_MODE = "restricted"
_WEBUI_SCOPE_CHANNEL = "websocket"
_MAX_DRAFT_SCOPES = 128


class WorkspaceGrantReceipt(TypedDict):
    """Operation-bound identity returned only with a successful grant upsert."""

    submitted_path: str
    canonical_path: str
    file_access: FolderFileAccess
    commands: bool
    grants_revision: int


def _scope_change_is_non_escalating(current: WorkspaceScope, requested: WorkspaceScope) -> bool:
    """Allow a remote request only when it keeps the project and does not add access."""
    return (
        requested.project_path == current.project_path
        and (not current.restrict_to_workspace or requested.restrict_to_workspace)
    )


def webui_workspace_state_path() -> Path:
    return get_webui_dir() / "workspace-state.json"


def default_webui_workspace_state() -> dict[str, Any]:
    return {
        "schema_version": WEBUI_WORKSPACE_STATE_SCHEMA_VERSION,
        "default_access_mode": "default",
        "updated_at": None,
    }


def normalize_webui_workspace_state(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raw = {}
    raw = cast(dict[str, Any], raw)
    state = default_webui_workspace_state()
    updated_at = raw.get("updated_at")
    state["updated_at"] = updated_at if isinstance(updated_at, str) else None
    default_access_mode = raw.get("default_access_mode")
    if default_access_mode in _DEFAULT_ACCESS_MODES:
        state["default_access_mode"] = default_access_mode
    return state


def read_webui_workspace_state() -> dict[str, Any]:
    path = webui_workspace_state_path()
    if not path.is_file():
        return default_webui_workspace_state()
    try:
        if path.stat().st_size > _MAX_STATE_FILE_BYTES:
            logger.warning("webui workspace state too large, ignoring: {}", path)
            return default_webui_workspace_state()
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("read webui workspace state failed {}: {}", path, e)
        return default_webui_workspace_state()
    return normalize_webui_workspace_state(raw)


def write_webui_workspace_state(raw: dict[str, Any]) -> dict[str, Any]:
    state = normalize_webui_workspace_state(raw)
    state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    encoded = json.dumps(
        state,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ).encode("utf-8")
    if len(encoded) > _MAX_STATE_FILE_BYTES:
        raise ValueError("workspace state is too large")

    path = webui_workspace_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "wb") as f:
        f.write(encoded)
        f.write(b"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    try:
        dir_fd = os.open(path.parent, os.O_RDONLY)
    except OSError:
        return state
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return state


def read_webui_default_access_mode() -> str:
    state = read_webui_workspace_state()
    mode = state.get("default_access_mode")
    return mode if mode in _DEFAULT_ACCESS_MODES else "default"


def write_webui_default_access_mode(mode: str) -> bool:
    if mode == _LEGACY_RESTRICTED_DEFAULT_ACCESS_MODE:
        mode = "default"
    if mode not in _DEFAULT_ACCESS_MODES:
        raise ValueError("default access mode must be default or full")
    state = read_webui_workspace_state()
    changed = state.get("default_access_mode") != mode
    if changed:
        state["default_access_mode"] = mode
        write_webui_workspace_state(state)
    return changed


def default_scope_for_webui(
    default_workspace: Path,
    default_restrict_to_workspace: bool,
) -> WorkspaceScope:
    # Full is chat-scoped process-local authority in permission v2. A saved
    # legacy default is presentation only and cannot authorize a new chat.
    return build_workspace_scope(
        default_workspace,
        "restricted",
        source_channel=_WEBUI_SCOPE_CHANNEL,
    )


def workspaces_payload(
    *,
    default_workspace: Path,
    default_restrict_to_workspace: bool,
    controls_available: bool,
    folder_picker_available: bool = False,
) -> dict[str, Any]:
    default_access_mode = read_webui_default_access_mode()
    default_scope = default_scope_for_webui(default_workspace, default_restrict_to_workspace)
    full_access_unavailable_reason = "controls_unavailable" if not controls_available else None
    payload = {
        "schema_version": WEBUI_WORKSPACE_STATE_SCHEMA_VERSION,
        "agent_home": str(Path(default_workspace).expanduser().resolve(strict=False)),
        "managed_access": False,
        "management": None,
        "default_access_mode": default_access_mode,
        "default_scope": {
            **default_scope.payload(),
            "effective_access": {
                "policy": "legacy",
                "source": "agent_home",
                "grant_root": None,
                "boundary": "folder" if default_scope.restrict_to_workspace else "unrestricted",
                "exists": default_scope.project_path.is_dir(),
                "read": default_scope.project_path.is_dir(),
                "write": default_scope.project_path.is_dir(),
                "commands": {
                    "requested": True,
                    "available": True,
                    "backend": "native",
                    "reason": None,
                },
            },
        },
        "controls": {
            "permission_v2": True,
            "can_change_project": controls_available,
            "can_use_full_access": controls_available and full_access_unavailable_reason is None,
            "full_access_unavailable_reason": full_access_unavailable_reason,
            "can_pick_folder": folder_picker_available,
            "can_manage_folders": False,
            "can_manage_catalog": False,
            "can_discover_repositories": False,
        },
    }
    return payload


class WebUIWorkspaceController:
    """Own WebUI project scope persistence and validation."""

    def __init__(
        self,
        *,
        session_manager: SessionManager | None,
        default_workspace: Path,
        default_restrict_to_workspace: bool,
        grant_store: FolderGrantStore | None = None,
        catalog: RepositoryCatalog | None = None,
        context_manager: ContextRepoManager | None = None,
        bus: Any = None,
        configured_exec_sandbox: bool = False,
        native_supervisor_available: bool | None = None,
    ) -> None:
        self._sessions = session_manager
        if session_manager is not None:
            session_manager.set_permission_lifecycle_observer(
                self.retire_permissions_for_lifecycle,
            )
        self.permission_owner: DesktopPermissionOwner | None = (
            session_manager.desktop_permissions if session_manager is not None else None
        )
        self._temporary_binding: Callable[[str], PermissionSourceBinding | None] | None = None
        self._temporary_mode_setter: Callable[[str, PermissionMode], None] | None = None
        self._deferred_full_sources: dict[str, PermissionSourceBinding] = {}
        self._default_workspace = default_workspace
        self._default_restrict_to_workspace = default_restrict_to_workspace
        self._configured_exec_sandbox = configured_exec_sandbox
        if native_supervisor_available is None:
            from kohaku.agent.tools.native_process import (
                native_supervisor_available as supervisor_available,
            )

            native_supervisor_available = supervisor_available()
        self._native_supervisor_available = native_supervisor_available
        self._draft_scopes: OrderedDict[str, WorkspaceScope] = OrderedDict()
        self.grant_store = grant_store
        self.catalog = catalog or RepositoryCatalog.for_workspace(
            default_workspace,
            sessions_root=(session_manager.sessions_root if session_manager is not None else None),
        )
        managed_context = context_manager or ContextRepoManager()
        self.focus_owner = (
            WorkspaceFocusOwner(
                sessions=session_manager,
                agent_home=default_workspace,
                grants=grant_store.view,
                policy=ResourceAccessPolicy(
                    workspace=default_workspace,
                    context_manager=managed_context,
                    restrict_to_workspace=default_restrict_to_workspace,
                    folder_grants=grant_store.view,
                    sandbox_default=True,
                ),
                catalog=self.catalog,
                bus=bus,
            )
            if session_manager is not None and grant_store is not None
            else None
        )

    def retire_permissions_for_lifecycle(
        self,
        session_key: str,
        reason: Literal["session_reset", "session_deleted"],
    ) -> None:
        """Fence Once and Full owners before reset or deletion can commit."""
        owner = self.permission_owner
        source = self._source_binding(session_key)
        if owner is None or source is None:
            return
        task_counts = None
        full_counts = None
        grant_store = self.grant_store
        if grant_store is not None:
            def task_count_snapshot() -> tuple[int, int]:
                return grant_store.view.session_native_process_counts(
                    session_key=session_key,
                    kind="task_once",
                )

            def full_count_snapshot() -> tuple[int, int]:
                return grant_store.view.session_native_process_counts(
                    session_key=session_key,
                    kind="chat_full",
                )

            task_counts = task_count_snapshot
            full_counts = full_count_snapshot
        owner.retire_source_for_lifecycle(
            session_key=session_key,
            source_binding=source,
            reason=reason,
            task_process_counts=task_counts,
            full_process_counts=full_counts,
        )

    def default_scope(self) -> WorkspaceScope:
        scope = default_scope_for_webui(
            self._default_workspace,
            self._default_restrict_to_workspace,
        )
        if self.focus_owner is not None and self.focus_owner.managed and scope.access_mode == "full":
            return build_workspace_scope(
                self._default_workspace, "restricted", source_channel=_WEBUI_SCOPE_CHANNEL,
            )
        return scope

    def full_access_unavailable_reason(self, *, controls_available: bool) -> str | None:
        if not controls_available:
            return "controls_unavailable"
        return None

    def clamp_effective_scope(self, scope: WorkspaceScope) -> WorkspaceScope:
        """Never restore a persisted Full scope as live permission."""
        if scope.access_mode != "full":
            return scope
        return build_workspace_scope(
            scope.project_path,
            "restricted",
            source_channel=_WEBUI_SCOPE_CHANNEL,
            preserve_path_identity=True,
        )

    def restricted_default_scope(self) -> WorkspaceScope:
        """Return the default workspace with access restricted for this request."""
        return build_workspace_scope(
            self._default_workspace,
            "restricted",
            source_channel=_WEBUI_SCOPE_CHANNEL,
        )

    def _scope_from_metadata_value(
        self,
        raw_scope: object,
        *,
        default_scope: WorkspaceScope | None = None,
        preserve_full: bool = False,
    ) -> WorkspaceScope:
        try:
            scope = validate_workspace_scope_payload(
                raw_scope,
                default_workspace=self._default_workspace,
                default_restrict_to_workspace=self._default_restrict_to_workspace,
                source_channel=_WEBUI_SCOPE_CHANNEL,
                allow_missing=bool(self.focus_owner and self.focus_owner.managed),
                preserve_path_identity=bool(self.focus_owner and self.focus_owner.managed),
            )
            return scope if preserve_full else self.clamp_effective_scope(scope)
        except WorkspaceScopeError:
            return default_scope if default_scope is not None else self.default_scope()

    def scope_for_indexed_metadata(
        self,
        raw_scope: object,
        *,
        scope_present: bool,
        default_scope: WorkspaceScope,
    ) -> WorkspaceScope:
        """Resolve a sidebar-only metadata snapshot without an authority-store read."""
        if not scope_present:
            return default_scope
        return self._scope_from_metadata_value(raw_scope, default_scope=default_scope)

    def scope_for_session_key(
        self,
        session_key: str,
        *,
        source_snapshot: SourceSnapshot | None = None,
        saved_source: SavedSourceMetadata | None = None,
        include_live_permissions: bool = True,
    ) -> WorkspaceScope:
        if source_snapshot is not None and source_snapshot.state.session_key != session_key:
            raise WorkspaceScopeError("workspace source does not match the session")
        if saved_source is not None and saved_source.state.session_key != session_key:
            raise WorkspaceScopeError("workspace source does not match the session")
        draft = self._draft_scopes.get(session_key)
        if draft is not None:
            self._draft_scopes.move_to_end(session_key)
            return draft
        if self._sessions is None:
            return self.default_scope()
        resolved_metadata: Mapping[object, object] | None = None
        if source_snapshot is None and saved_source is not None:
            if not saved_source.workspace_scope_present:
                return self.default_scope()
            raw_scope_value: object = saved_source.workspace_scope
        else:
            if source_snapshot is None:
                data = self._sessions.read_session_metadata(session_key)
                metadata: object = data.get("metadata") if data is not None else None
            else:
                metadata = source_snapshot.header["metadata"]
            if not isinstance(metadata, dict) or WORKSPACE_SCOPE_METADATA_KEY not in metadata:
                return self.default_scope()
            metadata_data = cast(dict[str, Any], metadata)
            resolved_metadata = cast(Mapping[object, object], metadata_data)
            raw_scope_value = cast(object, metadata_data.get(WORKSPACE_SCOPE_METADATA_KEY))
        scope = self._scope_from_metadata_value(
            raw_scope_value,
            preserve_full=include_live_permissions,
        )
        if scope.access_mode == "full":
            source = (
                self._source_binding(session_key)
                if source_snapshot is None
                else _snapshot_permission_source(source_snapshot)
            )
            reference = (
                self.permission_owner.full_reference(
                    session_key=session_key,
                    source_binding=source,
                )
                if source is not None and self.permission_owner is not None
                else None
            )
            if reference is None and include_live_permissions and source is not None:
                reference = self.restore_saved_full_permission(
                    session_key,
                    source,
                    metadata=resolved_metadata,
                )
            retiring = False
            if source is not None and self.permission_owner is not None:
                projection = self.permission_owner.projection(
                    session_key=session_key,
                    source_binding=source,
                )
                retiring = projection["state"] == "retiring"
            if reference is None and not retiring:
                return self.clamp_effective_scope(scope)
        return scope

    def restore_saved_full_permission(
        self,
        session_key: str,
        source: PermissionSourceBinding,
        *,
        metadata: Mapping[object, object] | None = None,
    ) -> WorkspaceFullAccessReference | None:
        """Rehydrate a session's saved Full mode for this runtime when safe."""
        owner = self.permission_owner
        sessions = self._sessions
        if owner is None or sessions is None or is_temporary_source_binding(source):
            return None
        existing = owner.full_reference(session_key=session_key, source_binding=source)
        if existing is not None:
            return existing
        if (
            self._configured_exec_sandbox
            or not self._native_supervisor_available
            or self.grant_store is None
        ):
            return None
        session = sessions.get_cached(session_key)
        if session is not None and not session.policy.persist:
            return None
        resolved_metadata: object = metadata
        if resolved_metadata is None:
            payload = sessions.read_session_metadata(session_key)
            resolved_metadata = payload.get("metadata") if payload is not None else None
        if not isinstance(resolved_metadata, Mapping):
            return None
        resolved_mapping = cast(Mapping[object, object], resolved_metadata)
        if resolved_mapping.get("webui") is not True:
            return None
        if (
            persisted_permission_mode_from_metadata(
                resolved_mapping,
                expected_source=source,
            )
            != "full"
        ):
            return None
        grant_store = self.grant_store
        try:
            grant_store.snapshot()
        except FolderGrantsUnavailableError:
            return None

        def full_process_counts() -> tuple[int, int]:
            return grant_store.view.session_native_process_counts(
                session_key=session_key,
                kind="chat_full",
            )

        return owner.restore_full(
            session_key=session_key,
            source_binding=source,
            persistent=True,
            configured_sandbox=self._configured_exec_sandbox,
            supervisor_available=self._native_supervisor_available,
            stores_healthy=True,
            process_counts=full_process_counts,
        )

    def folder_grants_allowed_for_session(self, session_key: str) -> bool:
        """Keep temporary sessions from inheriting this instance's external grants."""
        session = self._sessions.get_cached(session_key) if self._sessions is not None else None
        return session is None or session.policy.persist

    def payload(
        self,
        *,
        controls_available: bool,
        folder_picker_available: bool = False,
        management_available: bool = False,
    ) -> dict[str, Any]:
        payload = workspaces_payload(
            default_workspace=self._default_workspace,
            default_restrict_to_workspace=self._default_restrict_to_workspace,
            controls_available=controls_available,
            folder_picker_available=folder_picker_available,
        )
        owner = self.focus_owner
        if owner is not None:
            payload["managed_access"] = owner.managed
            payload["default_scope"] = self.scope_payload(self.default_scope())
            reason = self.full_access_unavailable_reason(controls_available=controls_available)
            payload["controls"]["full_access_unavailable_reason"] = reason
            payload["controls"]["can_use_full_access"] = controls_available and reason is None
            if management_available:
                try:
                    payload["management"] = owner.management_payload()
                except FolderGrantsUnavailableError:
                    raise
        can_manage = management_available and owner is not None
        payload["controls"]["can_manage_folders"] = can_manage
        payload["controls"]["can_manage_catalog"] = can_manage
        payload["controls"]["can_discover_repositories"] = can_manage
        return payload

    def scope_payload(
        self,
        scope: WorkspaceScope,
        *,
        permission_reference: WorkspacePermissionReference | None = None,
        permission_retiring: bool = False,
    ) -> WorkspaceScopePayload:
        owner = self.focus_owner
        if owner is not None:
            return owner.scope_payload(
                scope,
                permission_reference=permission_reference,
                permission_retiring=permission_retiring,
            )
        effective_access = cast(EffectiveWorkspaceAccess, {
            "policy": "legacy",
            "source": "agent_home" if scope.project_path == self._default_workspace.resolve(strict=False) else "none",
            "grant_root": None,
            "boundary": (
                "folder" if scope.restrict_to_workspace or self._default_restrict_to_workspace
                else "unrestricted"
            ),
            "exists": scope.project_path.is_dir(),
            "read": scope.project_path.is_dir(),
            "write": scope.project_path.is_dir(),
            "commands": {
                "requested": True,
                "available": True,
                "backend": "native",
                "reason": None,
            },
        })
        return {
            "project_path": str(scope.project_path),
            "project_name": scope.project_name,
            "access_mode": scope.access_mode,
            "effective_access": effective_access,
            "restrict_to_workspace": scope.restrict_to_workspace,
            "sandbox_status": cast(WorkspaceSandboxPayload, scope.sandbox_status.as_dict()),
        }

    def grant_snapshot(self) -> FolderGrantSnapshot:
        if self.grant_store is None:
            raise FolderGrantsUnavailableError("folder grants are unavailable")
        return self.grant_store.snapshot()

    def upsert_grant(self, payload: dict[str, Any]) -> FolderGrantSnapshot:
        return self._upsert_grant_result(payload).snapshot

    def upsert_grant_with_receipt(self, payload: dict[str, Any]) -> WorkspaceGrantReceipt:
        result = self._upsert_grant_result(payload)
        return {
            "submitted_path": result.submitted_path,
            "canonical_path": result.grant.path,
            "file_access": result.grant.file_access,
            "commands": result.grant.commands,
            "grants_revision": result.snapshot.revision,
        }

    def _upsert_grant_result(self, payload: dict[str, Any]) -> FolderGrantUpsertResult:
        if self.grant_store is None:
            raise FolderGrantsUnavailableError("folder grants are unavailable")
        expected_revision = _expected_revision(payload)
        grant_input = FolderGrantInput.model_validate({
            "path": payload.get("path"),
            "file_access": payload.get("file_access"),
            "commands": payload.get("commands"),
        })
        return self.grant_store.upsert_with_result(
            grant_input.model_dump(),
            expected_revision=expected_revision,
        )

    def revoke_grant(self, payload: dict[str, Any]) -> FolderGrantSnapshot:
        if self.grant_store is None:
            raise FolderGrantsUnavailableError("folder grants are unavailable")
        return self.grant_store.revoke(payload.get("path"), expected_revision=_expected_revision(payload))

    def edit_folder(self, payload: object) -> None:
        from kohaku.security.folder_locations import FolderLocationEdit, apply_folder_edit

        if self.grant_store is None:
            raise FolderGrantsUnavailableError("folder grants are unavailable")
        edit = FolderLocationEdit.model_validate(payload)
        if edit.access == "read_write" and self.focus_owner is not None:
            canonical = Path(edit.path).expanduser().resolve(strict=True)
            policy = self.focus_owner.policy
            if (policy.context_manager.find_repo_for_path(canonical) is not None
                    or policy.context_manager.find_target_repo_for_path(canonical) is not None):
                try:
                    policy.validate_path(canonical, "write", managed=True)
                except PermissionError as exc:
                    raise ValueError("configured_repository_has_own_policy") from exc
        apply_folder_edit(self.grant_store, self.catalog, edit)

    def remember_repository(self, payload: dict[str, Any]) -> RepositoryEntry:
        entry = RepositoryEntry.model_validate(payload.get("entry"))
        canonical = Path(entry.path).expanduser().resolve(strict=True)
        if not canonical.is_dir():
            raise ValueError("folder path must be an existing directory")
        if self.grant_store is not None and self.grant_store.view.is_private_path(canonical):
            raise ValueError("folder is inside private runtime storage")
        canonical_entry = entry.model_copy(update={"path": str(canonical)})
        self.catalog.update(canonical_entry)
        return canonical_entry

    def forget_repository(self, name: str) -> None:
        entries = self.catalog.entries()
        entry = next((candidate for candidate in entries if candidate.name == name), None)
        if entry is None:
            return
        if any(name in candidate.knowledge_repos for candidate in entries):
            raise RepositoryInUseError("repository_in_use")
        self.catalog.update(None, remove=name)

    def discover_repositories(
        self,
        path: str,
        *,
        trusted_ui: bool = False,
    ) -> RepositoryDiscoveryPayload:
        if self.focus_owner is None:
            raise FolderGrantsUnavailableError("folder grants are unavailable")
        return self.focus_owner.discover(path, trusted_ui=trusted_ui)

    def _external_binding(self, session_key: str) -> SessionHarnessBinding | None:
        payload = self._sessions.read_session_metadata(session_key) if self._sessions is not None else None
        return external_binding(payload.get("metadata") if payload is not None else None)

    def has_external_harness(self, session_key: str) -> bool:
        return self._external_binding(session_key) is not None

    def locked_harness_workspace(self, session_key: str) -> Path | None:
        binding = self._external_binding(session_key)
        return Path(binding.locked_workspace) if binding is not None and binding.locked_workspace else None

    def _scope_from_request(
        self,
        raw: Any,
        *,
        session_key: str | None,
        controls_available: bool,
    ) -> WorkspaceScope:
        """Resolve one requested scope against the current session scope."""
        current = self.scope_for_session_key(session_key) if session_key else self.default_scope()
        if raw is None:
            scope = current
        else:
            scope = validate_workspace_scope_payload(
                raw,
                default_workspace=self._default_workspace,
                default_restrict_to_workspace=self._default_restrict_to_workspace,
                source_channel=_WEBUI_SCOPE_CHANNEL,
            )
            if session_key is not None and (
                (locked := self.locked_harness_workspace(session_key)) is not None
                and scope.project_path != locked
            ):
                raise WorkspaceScopeError("harness_workspace_locked", status=409)
            # An explicit restricted request is Sandbox even when the chat has a
            # current Full grant. Only the explicit mode action may raise a request
            # to Full; a chat label or remembered preference never promotes it.
            if scope.access_mode == "full":
                if not controls_available or session_key is None or self.permission_owner is None:
                    raise WorkspaceScopeError("full_access_unavailable", status=409)
                source = self._source_binding(session_key)
                reference = self.permission_owner.full_reference(
                    session_key=session_key,
                    source_binding=source,
                ) if source is not None else None
                if reference is None:
                    raise WorkspaceScopeError("full_access_unavailable", status=409)
            if self.focus_owner is not None:
                self.focus_owner.validate_scope(scope)
        if scope.access_mode == "full" and not controls_available:
            raise WorkspaceScopeError("full_access_unavailable", status=409)
        if not controls_available and not _scope_change_is_non_escalating(current, scope):
            raise WorkspaceScopeError("workspace controls are localhost-only", status=403)
        return scope

    def scope_from_envelope(
        self,
        envelope: dict[str, Any],
        *,
        session_key: str | None,
        controls_available: bool,
    ) -> WorkspaceScope:
        return self._scope_from_request(
            envelope.get(WORKSPACE_SCOPE_METADATA_KEY),
            session_key=session_key,
            controls_available=controls_available,
        )

    def ingress_full_reference(
        self,
        chat_id: str,
        *,
        local_ui: bool,
        installation_id: str | None = None,
        request_turn_id: str | None = None,
        request_input_event_id: str | None = None,
    ) -> object | None:
        """Return private chat authority only after local or owner authentication."""
        from kohaku.webui.session_identity import is_valid_webui_chat_id

        if not is_valid_webui_chat_id(chat_id):
            return None
        if not local_ui and not installation_id:
            return None
        owner = self.permission_owner
        sessions = self._sessions
        if owner is None or sessions is None:
            return None
        key = webui_session_key(chat_id)
        metadata_payload = sessions.read_session_metadata(key)
        if metadata_payload is None:
            return None
        metadata = metadata_payload.get("metadata")
        if type(metadata) is not dict or cast(dict[str, object], metadata).get("webui") is not True:
            return None
        session = sessions.get_cached(key)
        if session is not None and not session.policy.persist:
            return None
        source = self._source_binding(key)
        if source is None:
            return None
        self.restore_saved_full_permission(
            key,
            source,
            metadata=cast(Mapping[object, object], metadata),
        )
        if not local_ui and not owner.authorizes_remote_full(
            installation_id=installation_id or "",
            session_key=key,
            source_binding=source,
        ):
            return None
        reference = owner.full_reference(
            session_key=key,
            source_binding=source,
            request_turn_id=request_turn_id,
            request_input_event_id=request_input_event_id,
        )
        if reference is None or not owner.authorizes_full(
            reference,
            session_key=key,
            source_binding=source,
            request_turn_id=request_turn_id,
        ):
            return None
        return reference

    def discard_temporary_permissions(
        self,
        chat_id: str,
        source: PermissionSourceBinding,
    ) -> None:
        """Retire an ephemeral Full grant when its transient chat ends."""
        owner = self.permission_owner
        if owner is None or not is_temporary_source_binding(source):
            return
        key = webui_session_key(chat_id)
        grant_store = self.grant_store

        def process_counts() -> tuple[int, int]:
            if grant_store is None:
                return 0, 0
            return grant_store.view.session_native_process_counts(
                session_key=key,
                kind="chat_full",
            )

        owner.disable_full(
            session_key=key,
            source_binding=source,
            active_turn=False,
            active_processes=0,
            unknown_processes=0,
            process_counts=process_counts,
            reason="session_deleted",
        )
        owner.clear_remote_full_consents(session_key=key)

    def temporary_full_reference(
        self,
        chat_id: str,
        source: PermissionSourceBinding,
        *,
        request_turn_id: str | None,
    ) -> object | None:
        """Resolve Temporary Chat Full only through the server-owned binding."""
        owner = self.permission_owner
        if owner is None or not is_temporary_source_binding(source):
            return None
        key = webui_session_key(chat_id)
        reference = owner.full_reference(
            session_key=key,
            source_binding=source,
            request_turn_id=request_turn_id,
        )
        if reference is None or not owner.authorizes_full(
            reference,
            session_key=key,
            source_binding=source,
            request_turn_id=request_turn_id,
        ):
            return None
        return reference

    def _validate_control_request_settings(
        self,
        payload: dict[str, object],
        chat_id: str,
    ) -> None:
        """Validate optional v1 control fields before any permission effect."""
        version = payload.get("request_settings_version")
        if version is None:
            return
        if type(version) is not int or version != 1:
            raise WorkspacePermissionActionError(409, "update_required")
        current = self.source_token(chat_id)
        source_token = payload.get("source_token")
        if current is not None:
            if not isinstance(source_token, str) or source_token != current:
                raise WorkspacePermissionActionError(409, "source_changed")
        elif source_token is not None and not isinstance(source_token, str):
            raise WorkspacePermissionActionError(400, "invalid_permission_request")
        confirmation = payload.get("full_confirmation_id")
        if confirmation is not None and not isinstance(confirmation, str):
            raise WorkspacePermissionActionError(400, "invalid_permission_request")

    def prepare_full(
        self,
        raw_payload: object,
        *,
        local_ui: bool,
        owner_authorized: bool = False,
        owner_installation_id: str | None = None,
    ) -> WorkspaceModeActionResult:
        """Persist an explicitly requested empty chat so Full can be enabled before its first turn."""
        if not local_ui and not owner_authorized:
            raise WorkspacePermissionActionError(403, "local_ui_required")
        if type(raw_payload) is not dict:
            raise WorkspacePermissionActionError(400, "invalid_permission_request")
        payload = cast(dict[str, object], raw_payload)
        if not {"chat_id"} <= set(payload) <= {
            "chat_id", "request_settings_version", "source_token", "full_confirmation_id",
        }:
            raise WorkspacePermissionActionError(400, "invalid_permission_request")
        chat_id = payload.get("chat_id")
        from kohaku.webui.session_identity import (
            is_valid_webui_chat_id,
            webui_session_key,
        )

        if not isinstance(chat_id, str) or not is_valid_webui_chat_id(chat_id):
            raise WorkspacePermissionActionError(400, "invalid_permission_request")
        self._validate_control_request_settings(payload, chat_id)
        temporary_source = self._temporary_source(chat_id)
        if temporary_source is not None:
            return self._prepare_temporary_full(
                chat_id,
                temporary_source,
                owner_installation_id=owner_installation_id,
            )
        if self._sessions is None or self.permission_owner is None:
            raise WorkspacePermissionActionError(503, "permission_state_unavailable")

        key = webui_session_key(chat_id)
        metadata_payload = self._sessions.read_session_metadata(key)
        if metadata_payload is None:
            scope = self._draft_scopes.get(key)
            if scope is None:
                raise WorkspacePermissionActionError(404, "session_not_found")
            if self._configured_exec_sandbox:
                raise WorkspacePermissionActionError(409, "full_access_unavailable")
            if not self._native_supervisor_available:
                raise WorkspacePermissionActionError(409, "full_access_unavailable")
            if not self._sessions.has_managed_authority:
                raise WorkspacePermissionActionError(503, "permission_state_unavailable")
            self._sessions.admit_persistent_write(key)
            self.persist_scope(chat_id, scope, create_if_absent=True)
        else:
            metadata = metadata_payload.get("metadata")
            if type(metadata) is not dict or cast(dict[str, object], metadata).get("webui") is not True:
                raise WorkspacePermissionActionError(404, "session_not_found")

        source = self._source_binding(key)
        if source is None:
            raise WorkspacePermissionActionError(503, "permission_state_unavailable")
        unavailable_reason = (
            "configured_sandbox" if self._configured_exec_sandbox
            else "supervisor_unavailable" if not self._native_supervisor_available
            else None
        )
        projection = self._permission_projection(
            key,
            source,
            can_enable_full=unavailable_reason is None,
            unavailable_reason=unavailable_reason,
        )
        identity = owner_installation_id or "local"
        confirmation_id = self.permission_owner.issue_full_confirmation(
            identity=identity,
            session_key=key,
            source_binding=source,
        )
        return {
            "workspace_scope": self.scope_payload(self.scope_for_session_key(key)),
            "workspace_permissions": projection,
            "source_token": self.source_token(chat_id),
            "full_confirmation_id": confirmation_id,
        }

    def validate_prepare_full_delivery(
        self,
        chat_id: object,
        prepared_result: object,
    ) -> str | None:
        """Refuse a successful prepare projection after its canonical source changes."""
        from kohaku.webui.session_identity import (
            is_valid_webui_chat_id,
            webui_session_key,
        )

        if not isinstance(chat_id, str) or not is_valid_webui_chat_id(chat_id):
            return "permission_changed"
        sessions = self._sessions
        owner = self.permission_owner
        if sessions is None or owner is None:
            return "permission_state_unavailable"
        key = webui_session_key(chat_id)
        source = self._source_binding(key)
        if source is None:
            return "source_changed"
        if type(prepared_result) is not dict:
            return "permission_changed"
        result = cast(dict[str, object], prepared_result)
        raw_permissions = result.get("workspace_permissions")
        if type(raw_permissions) is not dict:
            return "permission_changed"
        permissions = cast(dict[str, object], raw_permissions)
        prepared_runtime = permissions.get("runtime_id")
        prepared_revision = permissions.get("revision")
        if (
            not isinstance(prepared_runtime, str)
            or type(prepared_revision) is not int
            or prepared_revision < 0
        ):
            return "permission_changed"
        unavailable_reason = (
            "configured_sandbox" if self._configured_exec_sandbox
            else "supervisor_unavailable" if not self._native_supervisor_available
            else None
        )
        try:
            current = self._permission_projection(
                key,
                source,
                can_enable_full=unavailable_reason is None,
                unavailable_reason=unavailable_reason,
            )
        except Exception:
            return "permission_state_unavailable"
        if self._source_binding(key) != source:
            return "source_changed"
        if (
            prepared_runtime != owner.runtime_id
            or prepared_runtime != current["runtime_id"]
            or prepared_revision != current["revision"]
        ):
            return "permission_changed"
        return None

    def _prepare_temporary_full(
        self,
        chat_id: str,
        source: PermissionSourceBinding,
        *,
        owner_installation_id: str | None = None,
    ) -> WorkspaceModeActionResult:
        owner = self.permission_owner
        if owner is None:
            raise WorkspacePermissionActionError(503, "permission_state_unavailable")
        key = webui_session_key(chat_id)
        unavailable_reason: PermissionFullUnavailableReason | None = (
            "configured_sandbox" if self._configured_exec_sandbox
            else "supervisor_unavailable" if not self._native_supervisor_available
            else None
        )
        projection = self._permission_projection(
            key,
            source,
            can_enable_full=unavailable_reason is None,
            unavailable_reason=unavailable_reason,
        )
        confirmation_id = owner.issue_full_confirmation(
            identity=owner_installation_id or "local",
            session_key=key,
            source_binding=source,
        )
        return {
            "workspace_scope": self.scope_payload(
                self.ephemeral_scope(
                    "full" if projection["mode"] == "full" else "restricted"
                )
            ),
            "workspace_permissions": projection,
            "source_token": self._temporary_source_token(source),
            "full_confirmation_id": confirmation_id,
        }

    def _temporary_source_token(
        self,
        source: PermissionSourceBinding,
    ) -> str:
        raw = f"temporary:{source['incarnation']}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def _set_temporary_permission_mode(
        self,
        chat_id: str,
        mode: PermissionMode,
        runtime_id: str,
        expected_revision: int,
        source: PermissionSourceBinding,
        *,
        owner_installation_id: str | None,
    ) -> WorkspaceModeActionResult:
        owner = self.permission_owner
        setter = self._temporary_mode_setter
        if owner is None or setter is None:
            raise WorkspacePermissionActionError(503, "permission_state_unavailable")
        key = webui_session_key(chat_id)
        unavailable_reason: PermissionFullUnavailableReason | None = (
            "configured_sandbox" if self._configured_exec_sandbox
            else "supervisor_unavailable" if not self._native_supervisor_available
            else None
        )
        current = self._permission_projection(
            key,
            source,
            can_enable_full=unavailable_reason is None,
            unavailable_reason=unavailable_reason,
        )
        if runtime_id != owner.runtime_id or expected_revision != current["revision"]:
            raise WorkspacePermissionActionError(409, "permission_changed")
        grant_store = self.grant_store

        def process_counts() -> tuple[int, int]:
            if grant_store is None:
                return 0, 0
            return grant_store.view.session_native_process_counts(
                session_key=key,
                kind="chat_full",
            )

        if mode == "full":
            try:
                owner.enable_full(
                    session_key=key,
                    source_binding=source,
                    persistent=False,
                    existing=True,
                    local=True,
                    idle=True,
                    configured_sandbox=self._configured_exec_sandbox,
                    supervisor_available=self._native_supervisor_available,
                    stores_healthy=True,
                    process_counts=process_counts,
                )
            except WorkspacePermissionUnavailableError as exc:
                raise WorkspacePermissionActionError(409, "full_access_unavailable") from exc
            except WorkspacePermissionConflictError as exc:
                raise WorkspacePermissionActionError(409, exc.message) from exc
            if owner_installation_id is not None:
                owner.record_remote_full_consent(
                    installation_id=owner_installation_id,
                    session_key=key,
                    source_binding=source,
                )
        else:
            try:
                owner.disable_full(
                    session_key=key,
                    source_binding=source,
                    active_turn=False,
                    active_processes=0,
                    unknown_processes=0,
                    process_counts=process_counts,
                )
            except WorkspacePermissionConflictError as exc:
                raise WorkspacePermissionActionError(409, exc.message) from exc
        setter(chat_id, mode)
        scope = self.ephemeral_scope(mode)
        projection = self._permission_projection(
            key,
            source,
            can_enable_full=unavailable_reason is None,
            unavailable_reason=unavailable_reason,
        )
        return {
            "workspace_scope": self.scope_payload(scope, permission_retiring=projection["state"] == "retiring"),
            "workspace_permissions": projection,
            "source_token": self._temporary_source_token(source),
        }

    def set_permission_mode(
        self,
        raw_payload: object,
        *,
        local_ui: bool,
        owner_authorized: bool = False,
        owner_installation_id: str | None = None,
    ) -> WorkspaceModeActionResult | WorkspaceModeConflict:
        """Apply explicit chat-scoped Full/Restricted authority for a local UI or owner."""
        if not local_ui and not owner_authorized:
            raise WorkspacePermissionActionError(403, "local_ui_required")
        if type(raw_payload) is not dict:
            raise WorkspacePermissionActionError(400, "invalid_permission_request")
        payload = cast(dict[str, object], raw_payload)
        if not {
            "chat_id", "mode", "expected_runtime_id", "expected_permission_revision",
        } <= set(payload) <= {
            "chat_id", "mode", "expected_runtime_id", "expected_permission_revision",
            "request_settings_version", "source_token", "full_confirmation_id",
        }:
            raise WorkspacePermissionActionError(400, "invalid_permission_request")
        chat_id = payload.get("chat_id")
        mode = payload.get("mode")
        runtime_id = payload.get("expected_runtime_id")
        expected_revision = payload.get("expected_permission_revision")
        from kohaku.webui.session_identity import is_valid_webui_chat_id

        if (
            not isinstance(chat_id, str)
            or not is_valid_webui_chat_id(chat_id)
            or mode not in {"restricted", "full"}
            or not isinstance(runtime_id, str)
            or len(runtime_id) != 32
            or any(char not in "0123456789abcdef" for char in runtime_id)
            or type(expected_revision) is not int
            or expected_revision < 0
        ):
            raise WorkspacePermissionActionError(400, "invalid_permission_request")
        self._validate_control_request_settings(payload, chat_id)
        temporary_source = self._temporary_source(chat_id)
        permission_owner = self.permission_owner
        if permission_owner is None:
            raise WorkspacePermissionActionError(503, "permission_state_unavailable")
        if (
            payload.get("request_settings_version") == 1
            and mode == "full"
        ):
            confirmation_id = payload.get("full_confirmation_id")
            source = temporary_source or self._source_binding(webui_session_key(chat_id))
            if (
                not isinstance(confirmation_id, str)
                or source is None
                or not permission_owner.consume_full_confirmation(
                    identity=owner_installation_id or "local",
                    session_key=webui_session_key(chat_id),
                    source_binding=source,
                    confirmation_id=confirmation_id,
                )
            ):
                raise WorkspacePermissionActionError(409, "confirmation_required")
        if temporary_source is not None:
            if mode not in {"restricted", "full"}:
                raise WorkspacePermissionActionError(400, "invalid_permission_request")
            return self._set_temporary_permission_mode(
                chat_id,
                cast(PermissionMode, mode),
                runtime_id,
                expected_revision,
                temporary_source,
                owner_installation_id=owner_installation_id,
            )
        if self._sessions is None or self.permission_owner is None:
            raise WorkspacePermissionActionError(503, "permission_state_unavailable")

        key = webui_session_key(chat_id)
        metadata_payload = self._sessions.read_session_metadata(key)
        if metadata_payload is None:
            raise WorkspacePermissionActionError(404, "session_not_found")
        metadata = metadata_payload.get("metadata")
        if type(metadata) is not dict or cast(dict[str, object], metadata).get("webui") is not True:
            raise WorkspacePermissionActionError(404, "session_not_found")
        session = self._sessions.get_cached(key)
        if session is not None and not session.policy.persist:
            raise WorkspacePermissionActionError(409, "full_access_unavailable")
        source = self._source_binding(key)
        if source is None:
            raise WorkspacePermissionActionError(503, "permission_state_unavailable")
        current_projection = self._permission_projection(
            key,
            source,
            can_enable_full=True,
            unavailable_reason=None,
        )
        if (
            runtime_id != self.permission_owner.runtime_id
            or expected_revision != current_projection["revision"]
        ):
            raise WorkspacePermissionActionError(409, "permission_changed")

        scope = self.scope_for_session_key(key)
        if (
            mode == "restricted"
            and current_projection["mode"] == "restricted"
            and current_projection["state"] == "active"
            and scope.access_mode == "restricted"
        ):
            return {
                "workspace_scope": self.scope_payload(scope),
                "workspace_permissions": current_projection,
            }
        if (
            mode == "full"
            and current_projection["mode"] == "full"
            and current_projection["state"] == "active"
        ):
            if owner_installation_id is not None:
                self.permission_owner.record_remote_full_consent(
                    installation_id=owner_installation_id,
                    session_key=key,
                    source_binding=source,
                )
            return {
                "workspace_scope": self.scope_payload(
                    self._scope_for_mode(
                        scope.project_path,
                        "full",
                        selection_source=scope.selection_source,
                    )
                ),
                "workspace_permissions": current_projection,
            }
        if mode == "full":
            active_turn = _session_has_active_turn(self._sessions, key, chat_id)
            deferred = active_turn and current_projection["mode"] == "restricted"
            if active_turn and not deferred:
                raise WorkspacePermissionActionError(409, "chat_running")
            grant_store = self.grant_store
            if self.focus_owner is None or grant_store is None:
                raise WorkspacePermissionActionError(503, "permission_state_unavailable")
            try:
                grant_store.snapshot()
                source_scope = self._scope_for_mode(
                    scope.project_path,
                    "full",
                    selection_source=scope.selection_source,
                )

                def full_only_counts() -> tuple[int, int]:
                    return grant_store.view.session_native_process_counts(
                        session_key=key,
                        kind="chat_full",
                    )

                def process_counts() -> tuple[int, int]:
                    return _sum_native_counts(
                        grant_store.view.session_native_process_counts(
                            session_key=key,
                            kind="task_once",
                        ),
                        full_only_counts(),
                    )

                self.permission_owner.enable_full(
                    session_key=key,
                    source_binding=source,
                    persistent=session is None or session.policy.persist,
                    existing=True,
                    local=True,
                    idle=True,
                    configured_sandbox=self._configured_exec_sandbox,
                    supervisor_available=self._native_supervisor_available,
                    stores_healthy=True,
                    persist=lambda _epoch: self.persist_scope(
                        chat_id,
                        source_scope,
                        create_if_absent=False,
                        permission_mode_record=build_persisted_permission_mode("full", source),
                    ),
                    process_counts=full_only_counts if deferred else process_counts,
                    expire_tasks=not deferred,
                )
                if deferred:
                    # The running turn keeps its captured scope. The selected
                    # mode is current for the next request and can be rolled
                    # back until that request is admitted.
                    self._deferred_full_sources[chat_id] = source
                if owner_installation_id is not None:
                    self.permission_owner.record_remote_full_consent(
                        installation_id=owner_installation_id,
                        session_key=key,
                        source_binding=source,
                    )
            except WorkspacePermissionUnavailableError as exc:
                if exc.reason == "permission_retiring":
                    raise WorkspacePermissionActionError(409, "permission_retiring") from None
                raise WorkspacePermissionActionError(409, "full_access_unavailable") from None
            except WorkspacePermissionConflictError as exc:
                raise WorkspacePermissionActionError(409, exc.message) from None
            except FolderGrantsUnavailableError:
                raise WorkspacePermissionActionError(503, "folder_grants_unavailable") from None
        else:
            native_counts: Callable[[], tuple[int, int]] | None = None
            grant_store = self.grant_store
            if grant_store is not None:
                def full_native_counts() -> tuple[int, int]:
                    return grant_store.view.session_native_process_counts(
                        session_key=key,
                        kind="chat_full",
                    )

                native_counts = full_native_counts
            active_turn = _session_has_active_turn(self._sessions, key, chat_id)
            deferred_source = self._deferred_full_sources.get(chat_id)
            rollback_only = bool(
                active_turn
                and deferred_source is not None
                and deferred_source == source
            )
            try:
                self.permission_owner.disable_full(
                    session_key=key,
                    source_binding=source,
                    active_turn=active_turn and not rollback_only,
                    active_processes=0,
                    unknown_processes=0,
                    process_counts=native_counts,
                )
                self._deferred_full_sources.pop(chat_id, None)
            except WorkspacePermissionConflictError as exc:
                current_scope = self._scope_for_mode(
                    scope.project_path,
                    "full",
                    selection_source=scope.selection_source,
                )
                projection = self.permission_owner.projection(
                    session_key=key,
                    source_binding=source,
                    can_enable_full=False,
                    full_access_unavailable_reason="permission_retiring",
                )
                error_payload: WorkspaceModeConflictErrorPayload = {
                    "status": 409,
                    "message": exc.message,
                }
                conflict: WorkspaceModeConflict = {
                    "error": error_payload,
                    "workspace_scope": self.scope_payload(
                        current_scope,
                        permission_retiring=True,
                    ),
                    "workspace_permissions": projection,
                }
                return conflict
            restricted = self._scope_for_mode(
                scope.project_path,
                "restricted",
                selection_source=scope.selection_source,
            )
            try:
                self.persist_scope(
                    chat_id,
                    restricted,
                    create_if_absent=False,
                    permission_mode_record=build_persisted_permission_mode("restricted", source),
                )
            except Exception:
                # The private reference was already fenced; a stale persisted
                # Full label is clamped on every subsequent read.
                raise WorkspacePermissionActionError(503, "permission_state_unavailable") from None

        new_scope = self.scope_for_session_key(key)
        prefs = self._sessions.read_next_turn_preferences(key)
        if prefs is not None and isinstance(next_raw := prefs.get("workspace_scope"), dict):
            self._sessions.update_next_turn_preferences(
                key,
                {"workspace_scope": {**next_raw, "access_mode": mode}},
            )
        final_source = self._source_binding(key)
        if final_source is None:
            raise WorkspacePermissionActionError(503, "permission_state_unavailable")
        projection = self._permission_projection(
            key,
            final_source,
            can_enable_full=(
                mode == "restricted"
                and not self._configured_exec_sandbox
                and self._native_supervisor_available
            ),
            unavailable_reason=(
                "configured_sandbox" if self._configured_exec_sandbox
                else "supervisor_unavailable" if not self._native_supervisor_available
                else None
            ),
        )
        full_reference = (
            self.permission_owner.full_reference(
                session_key=key,
                source_binding=final_source,
            )
            if mode == "full"
            else None
        )
        return {
            "workspace_scope": self.scope_payload(
                new_scope,
                permission_reference=full_reference,
            ),
            "workspace_permissions": projection,
        }

    def _source_binding(self, session_key: str) -> PermissionSourceBinding | None:
        if self._sessions is None:
            return None
        try:
            backend = self._sessions.source_backend(session_key)
            if backend is None:
                return None
            header_state = backend.source.read_source_header_state(session_key)
            if header_state is None:
                return None
            state, _header = header_state
        except Exception:
            return None
        return {
            "store_identity": state.store_identity,
            "incarnation": state.incarnation,
            "generation": state.generation,
        }

    _REQUEST_DEFAULTS_KEY = "webui_request_defaults"

    def source_token(self, chat_id: str) -> str | None:
        """Return a content-free token bound to the current source."""
        temporary = self._temporary_source(chat_id)
        if temporary is not None:
            return self._temporary_source_token(temporary)
        source = self._source_binding(webui_session_key(chat_id))
        if source is None:
            return None
        return self._source_token_for(source)

    @staticmethod
    def _source_token_for(source: PermissionSourceBinding) -> str:
        return permission_source_token(source)

    def remember_request_defaults(
        self,
        chat_id: str,
        scope: WorkspaceScope,
        *,
        skip_if_unchanged: bool = False,
    ) -> int:
        """Record accepted chat defaults once, in server acceptance order."""
        sessions = self._sessions
        if sessions is None:
            return 0
        key = webui_session_key(chat_id)
        payload = sessions.read_session_metadata(key)
        if payload is None:
            return 0
        metadata = payload.get("metadata")
        current: dict[str, Any] = {}
        if type(metadata) is dict:
            candidate = cast(dict[str, Any], metadata).get(self._REQUEST_DEFAULTS_KEY)
            if type(candidate) is dict:
                current = cast(dict[str, Any], candidate)
        revision = current.get("revision")
        if (
            skip_if_unchanged
            and type(revision) is int
            and revision > 0
            and current.get("project_path") == str(scope.project_path)
            and current.get("access_mode") == scope.access_mode
        ):
            return revision
        next_revision = (revision if type(revision) is int and revision >= 0 else 0) + 1
        sessions.upsert_session_metadata(
            key,
            {
                self._REQUEST_DEFAULTS_KEY: {
                    "project_path": str(scope.project_path),
                    "access_mode": scope.access_mode,
                    "revision": next_revision,
                    "updated_at": int(time.time()),
                }
            },
            create_if_absent=False,
        )
        return next_revision

    def set_temporary_owners(
        self,
        *,
        binding: Callable[[str], PermissionSourceBinding | None],
        set_mode: Callable[[str, PermissionMode], None],
    ) -> None:
        """Attach the transient chat owner without exposing it to clients."""
        self._temporary_binding = binding
        self._temporary_mode_setter = set_mode

    def ephemeral_scope(self, mode: PermissionMode) -> WorkspaceScope:
        """Return the in-memory scope for an active Temporary Chat."""
        return self._scope_for_mode(self._default_workspace, mode)

    def _temporary_source(self, chat_id: str) -> PermissionSourceBinding | None:
        resolver = self._temporary_binding
        if resolver is None:
            return None
        try:
            binding = resolver(chat_id)
        except Exception:
            return None
        return binding if isinstance(binding, dict) else None

    def _observe_full_retirement_activity(
        self,
        session_key: str,
        source: PermissionSourceBinding,
    ) -> None:
        """Observe current turn state, conservatively retaining activity across source changes."""
        sessions = self._sessions
        owner = self.permission_owner
        if sessions is None or owner is None:
            return
        if not owner.has_full_retirement(session_key=session_key, source_binding=source):
            return
        from kohaku.webui.session_identity import webui_chat_id

        chat_id = webui_chat_id(session_key)
        if chat_id is None:
            return
        active_turn = True
        if self._source_binding(session_key) == source:
            active_turn = _session_has_active_turn(sessions, session_key, chat_id)
            if self._source_binding(session_key) != source:
                # A changed or unreadable source cannot prove that its turn is idle.
                active_turn = True
        owner.observe_full_retirement_activity(
            session_key=session_key,
            source_binding=source,
            active_turn=active_turn,
        )

    def _scope_for_mode(
        self,
        path: Path,
        mode: str,
        *,
        selection_source: Literal["user", "tool"] = "user",
    ) -> WorkspaceScope:
        return build_workspace_scope(
            path,
            mode,
            source_channel=_WEBUI_SCOPE_CHANNEL,
            selection_source=selection_source,
            preserve_path_identity=bool(self.focus_owner and self.focus_owner.managed),
        )

    def _permission_projection(
        self,
        session_key: str,
        source: PermissionSourceBinding,
        *,
        can_enable_full: bool,
        unavailable_reason: PermissionFullUnavailableReason | None,
        metadata: Mapping[object, object] | None = None,
    ) -> WorkspacePermissionProjection:
        owner = self.permission_owner
        if owner is None:
            raise WorkspacePermissionActionError(503, "permission_state_unavailable")
        self._observe_full_retirement_activity(session_key, source)
        if self.grant_store is not None:
            try:
                active, unknown = self.grant_store.view.session_native_process_counts(
                    session_key=session_key,
                    kind="chat_full",
                )
            except FolderGrantsUnavailableError:
                raise WorkspacePermissionActionError(503, "permission_state_unavailable") from None
            owner.observe_full_residual_counts(
                session_key=session_key,
                source_binding=source,
                active_processes=active,
                unknown_processes=unknown,
            )
        self.restore_saved_full_permission(
            session_key,
            source,
            metadata=metadata,
        )
        projection = owner.projection(
            session_key=session_key,
            source_binding=source,
            can_enable_full=can_enable_full,
            full_access_unavailable_reason=unavailable_reason,
        )
        projection["source_token"] = self._source_token_for(source)
        return projection

    def next_scope_for_session_key(
        self,
        session_key: str,
        *,
        include_live_permissions: bool = True,
    ) -> WorkspaceScope | None:
        """Return the pending next-turn workspace scope preference, if one exists."""
        if self._sessions is None:
            return None
        prefs = self._sessions.read_next_turn_preferences(session_key)
        if prefs is None:
            return None
        raw_scope = prefs.get("workspace_scope")
        if not isinstance(raw_scope, dict):
            return None
        scope = self._scope_from_metadata_value(
            cast(dict[str, Any], raw_scope),
            preserve_full=include_live_permissions,
        )
        if scope.access_mode == "full":
            source = self._source_binding(session_key)
            reference = (
                self.permission_owner.full_reference(
                    session_key=session_key,
                    source_binding=source,
                )
                if source is not None and self.permission_owner is not None
                else None
            )
            if reference is None and include_live_permissions and source is not None:
                reference = self.restore_saved_full_permission(session_key, source)
            retiring = False
            if source is not None and self.permission_owner is not None:
                projection = self.permission_owner.projection(
                    session_key=session_key,
                    source_binding=source,
                )
                retiring = projection["state"] == "retiring"
            if reference is None and not retiring:
                return self.clamp_effective_scope(scope)
        return scope

    def set_next_turn_scope(
        self,
        chat_id: str,
        raw_or_envelope: dict[str, Any],
        *,
        controls_available: bool = True,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Validate and persist a next-turn working folder without mutating active work."""
        session_key = webui_session_key(chat_id)
        if (
            "next_workspace_scope" in raw_or_envelope
            or WORKSPACE_SCOPE_METADATA_KEY in raw_or_envelope
        ):
            raw = (
                raw_or_envelope["next_workspace_scope"]
                if "next_workspace_scope" in raw_or_envelope
                else raw_or_envelope[WORKSPACE_SCOPE_METADATA_KEY]
            )
        else:
            raw = raw_or_envelope
        scope = self._scope_from_request(
            raw,
            session_key=session_key,
            controls_available=controls_available,
        )
        prefs = None
        if self._sessions is not None:
            prefs = self._sessions.update_next_turn_preferences(
                session_key,
                {"workspace_scope": scope.metadata()},
                expected_revision=expected_revision,
            )
        if prefs is None:
            self._draft_scopes[session_key] = scope
            self._draft_scopes.move_to_end(session_key)
            while len(self._draft_scopes) > _MAX_DRAFT_SCOPES:
                self._draft_scopes.popitem(last=False)
        active_scope = self.scope_for_session_key(session_key)
        result: dict[str, Any] = {
            "workspace_scope": self.scope_payload(active_scope),
            "next_workspace_scope": self.scope_payload(scope),
            "source_token": self.source_token(chat_id),
        }
        if prefs is not None:
            result["next_turn_revision"] = prefs.revision
        return result

    set_next_workspace_scope = set_next_turn_scope

    def retire_once_tasks_for_new_turn(self, chat_id: str) -> None:
        """Retire any live Once task grants before admitting a new turn."""
        if self._sessions is None or self.permission_owner is None:
            return
        session_key = webui_session_key(chat_id)
        source = self._source_binding(session_key)
        if source is None:
            return
        self.permission_owner.retire_tasks_for_source(
            session_key=session_key,
            source_binding=source,
            reason="task_replaced",
            active_turn=False,
        )

    def scope_for_new_chat(
        self,
        envelope: dict[str, Any],
        *,
        controls_available: bool,
    ) -> WorkspaceScope:
        return self.scope_from_envelope(
            envelope,
            session_key=None,
            controls_available=controls_available,
        )

    def scope_for_set_request(
        self,
        envelope: dict[str, Any],
        *,
        chat_id: str,
        chat_running: bool,
        controls_available: bool,
    ) -> WorkspaceScope:
        is_next_turn = (
            envelope.get("next_turn") is True
            or envelope.get("target") == "next_turn"
            or "next_workspace_scope" in envelope
        )
        if chat_running and not is_next_turn:
            raise WorkspaceScopeError("chat_running", status=409)
        raw = (
            envelope.get("next_workspace_scope")
            if "next_workspace_scope" in envelope
            else envelope.get(WORKSPACE_SCOPE_METADATA_KEY)
        )
        return self._scope_from_request(
            raw,
            session_key=webui_session_key(chat_id),
            controls_available=controls_available,
        )

    def scope_for_temporary_message(
        self,
        envelope: dict[str, Any],
        policy_scope: WorkspaceScope,
    ) -> WorkspaceScope:
        """Use the submitted temporary scope while keeping its transient project."""
        raw = envelope.get(WORKSPACE_SCOPE_METADATA_KEY)
        if raw is None:
            return policy_scope
        scope = validate_workspace_scope_payload(
            raw,
            default_workspace=policy_scope.project_path,
            default_restrict_to_workspace=policy_scope.restrict_to_workspace,
            source_channel=_WEBUI_SCOPE_CHANNEL,
        )
        if scope.project_path != policy_scope.project_path:
            raise WorkspaceScopeError("temporary_scope_changed", status=409)
        return scope

    def scope_for_message(
        self,
        envelope: dict[str, Any],
        *,
        chat_id: str,
        chat_running: bool,
        controls_available: bool,
    ) -> WorkspaceScope:
        # Messages use the server-owned session scope. A scope change is an
        # explicit control mutation, never a property of a chat message.
        session_key = webui_session_key(chat_id)
        is_steer = envelope.get("request_intent") == "steer"
        content = envelope.get("content")
        stripped = content.strip() if isinstance(content, str) else ""
        is_stop = stripped == "/stop" and not envelope.get("media")
        is_model_cmd = (
            bool(stripped)
            and stripped.lower().split(maxsplit=1)[0] == "/model"
            and not envelope.get("media")
        )
        if is_steer or is_stop or is_model_cmd:
            return self._scope_from_request(
                None,
                session_key=session_key,
                controls_available=controls_available,
            )
        if (
            not chat_running and self._sessions is not None
            and self.locked_harness_workspace(session_key) is None
        ):
            prefs = self._sessions.read_next_turn_preferences(session_key)
            if prefs is not None and isinstance(next_raw := prefs.get("workspace_scope"), dict):
                self.retire_once_tasks_for_new_turn(chat_id)
                return self._scope_from_request(
                    next_raw,
                    session_key=session_key,
                    controls_available=controls_available,
                )
        return self._scope_from_request(
            None,
            session_key=session_key,
            controls_available=controls_available,
        )

    def persist_scope(
        self,
        chat_id: str,
        scope: WorkspaceScope,
        *,
        create_if_absent: bool = True,
        permission_mode_record: PersistedSessionPermissionMode | None = None,
    ) -> None:
        """Persist after accepted message dispatch; staging may update existing state only."""
        session_key = webui_session_key(chat_id)
        if self._sessions is not None:
            scope_meta = scope.metadata()
            payload = self._sessions.read_session_metadata(session_key)
            raw_meta = payload.get("metadata") if isinstance(payload, dict) else None
            metadata = cast(dict[str, Any], raw_meta) if isinstance(raw_meta, dict) else None
            needs_upsert = (
                metadata is None
                or metadata.get("webui") is not True
                or metadata.get(WORKSPACE_SCOPE_METADATA_KEY) != scope_meta
                or (
                    permission_mode_record is not None
                    and metadata.get(SESSION_PERMISSION_MODE_METADATA_KEY)
                    != permission_mode_record
                )
            )
            binding = external_binding(metadata)
            if binding is not None and binding.locked_workspace not in (None, str(scope.project_path)):
                raise WorkspaceScopeError("harness_workspace_locked", status=409)
            if needs_upsert:
                updates: dict[str, Any] = {
                    "webui": True,
                    WORKSPACE_SCOPE_METADATA_KEY: scope_meta,
                }
                if permission_mode_record is not None:
                    updates[SESSION_PERMISSION_MODE_METADATA_KEY] = permission_mode_record
                self._sessions.upsert_session_metadata(
                    session_key,
                    updates,
                    create_if_absent=create_if_absent,
                )
            if metadata is None or metadata.get("next_turn_preferences") is not None:
                self._sessions.consume_next_turn_preferences(
                    session_key,
                    {"workspace_scope": scope_meta},
                )
        self._draft_scopes.pop(session_key, None)
        if scope.access_mode == "full":
            self._deferred_full_sources.pop(chat_id, None)

    def mark_full_request_admitted(self, chat_id: str) -> None:
        """A Full request is now queued or running for this chat."""
        self._deferred_full_sources.pop(chat_id, None)

    def stage_scope(
        self, chat_id: str, scope: WorkspaceScope, *, next_turn: bool = False
    ) -> None:
        """Keep a new chat's scope transient until its first accepted message."""
        session_key = webui_session_key(chat_id)
        if (
            self._sessions is not None
            and self._sessions.read_session_metadata(session_key) is not None
        ):
            if (
                next_turn
                or _session_has_active_turn(self._sessions, session_key, chat_id)
                or _session_has_pending_recovery_request(self._sessions, session_key)
            ):
                if (
                    self._sessions.update_next_turn_preferences(
                        session_key,
                        {"workspace_scope": scope.metadata()},
                    )
                    is not None
                ):
                    return
            self.persist_scope(chat_id, scope, create_if_absent=False)
            self._sessions.update_next_turn_preferences(
                session_key,
                {},
                removals=("workspace_scope",),
            )
            return
        self._draft_scopes[session_key] = scope
        self._draft_scopes.move_to_end(session_key)
        while len(self._draft_scopes) > _MAX_DRAFT_SCOPES:
            self._draft_scopes.popitem(last=False)

    def discard_draft_scope(self, session_key: str) -> bool:
        """Discard the staged scope for a chat that has not persisted yet."""
        return self._draft_scopes.pop(session_key, None) is not None


class RepositoryInUseError(ValueError):
    """A catalog entry is still linked by another repository."""


class WorkspacePermissionActionError(Exception):
    """Stable permission-v2 mutation error without private source details."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _snapshot_permission_source(snapshot: SourceSnapshot) -> PermissionSourceBinding:
    return {
        "store_identity": snapshot.state.store_identity,
        "incarnation": snapshot.state.incarnation,
        "generation": snapshot.state.generation,
    }


def _session_has_pending_recovery_request(sessions: SessionManager, key: str) -> bool:
    try:
        payload = sessions.read_session_metadata(key)
        if payload is None:
            return False
        metadata = payload.get("metadata")
        if not isinstance(metadata, dict):
            return False
        raw = cast(dict[str, Any], metadata).get("workspace_access_request")
        return isinstance(raw, dict) and cast(dict[str, Any], raw).get("status") in {
            "pending",
            "ready",
        }
    except Exception:
        return False


def _session_has_active_turn(sessions: SessionManager, key: str, chat_id: str) -> bool:
    from kohaku.session.pending_followups import parse_pending_followup_records
    from kohaku.session.persistence_metadata import SOURCE_PENDING_FOLLOWUPS_METADATA_KEY
    from kohaku.session.webui_turns import websocket_turn_wall_started_at

    if websocket_turn_wall_started_at(chat_id) is not None:
        return True
    try:
        backend = sessions.source_backend(key)
        if backend is None:
            return True
        header_state = backend.source.read_source_header_state(key)
        if header_state is None:
            return True
        _state, header = header_state
        metadata = header["metadata"]
        if metadata.get("execution_lease") is not None:
            return True
        return bool(parse_pending_followup_records(
            metadata.get(SOURCE_PENDING_FOLLOWUPS_METADATA_KEY, []),
        ))
    except Exception:
        return True


def _expected_revision(payload: dict[str, Any]) -> int:
    revision = payload.get("expected_revision")
    if type(revision) is not int or revision < 0:
        raise ValueError("expected_revision must be a nonnegative integer")
    return revision


def _sum_native_counts(
    first: tuple[int, int],
    second: tuple[int, int],
) -> tuple[int, int]:
    return first[0] + second[0], first[1] + second[1]
