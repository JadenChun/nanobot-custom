"""Owner consent for Home actions. Destination permissions still apply independently."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from kohaku.config.schema import Config
from kohaku.projects.models import SourceOrigin
from kohaku.security.desktop_permissions import (
    SESSION_PERMISSION_MODE_METADATA_KEY,
    PermissionSourceBinding,
    persisted_permission_mode_from_metadata,
)
from kohaku.security.workspace_policy import is_path_within
from kohaku.webui.session_identity import webui_chat_id

if TYPE_CHECKING:
    from kohaku.agent.loop import AgentLoop


def _mapping(value: object) -> dict[str, Any]:
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


class HomeApprovalPolicy:
    def __init__(self, agent: AgentLoop, config: Callable[[], Config]) -> None:
        self.agent = agent
        self.sessions = agent.sessions
        self.config = config

    def enabled(self) -> bool:
        try:
            return self.config().superagent.dispatch.auto_approve_chats
        except Exception:
            return False

    def sandbox(self, origin: SourceOrigin) -> bool:
        """Only a positively identified Sandbox chat can skip Full access consent."""
        key = origin.session_key
        try:
            saved = self.sessions.read_saved_source_metadata(key)
            if not saved or not saved.webui or not origin.same_origin(saved.state):
                return False
            header = self.sessions.read_session_metadata(key)
            if not header or not isinstance(header.get("metadata"), dict):
                return False
            metadata = _mapping(header["metadata"])
            scope = _mapping(saved.workspace_scope)
            if saved.workspace_scope_present:
                if scope.get("access_mode") != "restricted":
                    return False
            elif self.agent.workspace_scopes.default().access_mode != "restricted":
                return False
            source: PermissionSourceBinding = {
                "store_identity": origin.store_identity, "generation": origin.generation,
                "incarnation": origin.incarnation,
            }
            if (SESSION_PERMISSION_MODE_METADATA_KEY in metadata and
                    persisted_permission_mode_from_metadata(metadata, expected_source=source) != "restricted"):
                return False
            if self.sessions.desktop_permissions.full_reference(session_key=key, source_binding=source):
                return False
            pending = self.sessions.read_next_turn_preferences(key)
            if pending:
                queued = pending.get("workspace_scope")
                if pending.get("permission_mode") not in (None, "restricted") or (
                    queued is not None and _mapping(queued).get("access_mode") != "restricted"
                ):
                    return False
            return True
        except Exception:
            return False

    def can_automate(
        self, action: str, *, origin: SourceOrigin | None = None, folder: str | None = None,
        replacement: bool = False, worktree: bool = False, archived: frozenset[str] = frozenset(),
    ) -> bool:
        if action in {"read", "status"}:
            return True
        if not self.enabled():
            return False
        if action == "send":
            return origin is not None and self.sandbox(origin)
        if action != "start" or not folder or replacement or worktree:
            return False
        try:
            return self._in_use(Path(folder), archived)
        except Exception:
            return False

    def _in_use(self, folder: Path, archived: frozenset[str]) -> bool:
        from kohaku.webui.sidebar_state import read_webui_sidebar_state

        target = folder.resolve(strict=True)
        if not target.is_dir() or is_path_within(Path.home(), target):
            return False
        grants = self.agent.context.folder_grants
        if grants is not None:
            grant = grants.effective_grant_for(target)
            if grants.is_private_path(target) or (grant and grant.file_access == "read_only"):
                return False

        def eligible(root: Path) -> bool:
            # Never expand an old folder selection through a newly substituted link.
            return (root.is_absolute() and root.resolve(strict=True) == root
                    and not is_path_within(Path.home(), root) and is_path_within(target, root))

        if eligible(self.sessions.workspace):
            return True
        excluded = archived.union(read_webui_sidebar_state(strict=True)["archived_keys"])
        for item in self.sessions.list_sessions():
            key = str(item["key"])
            if key in excluded or not webui_chat_id(key):
                continue
            saved = self.sessions.read_saved_source_metadata(key)
            if not saved or not saved.webui:
                continue
            header = self.sessions.read_session_metadata(key)
            metadata = _mapping(header.get("metadata") if header else None)
            scope = _mapping(metadata.get("workspace_scope"))
            if scope.get("selection_source") != "user":
                continue
            binding = _mapping(metadata.get("harness_binding"))
            path = binding.get("locked_workspace") or scope.get("project_path")
            if isinstance(path, str) and path and Path(path).is_dir() and eligible(Path(path)):
                return True
        return False
