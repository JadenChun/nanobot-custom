"""HTTP API handler extracted from WebSocketChannel.

Handles all non-WebSocket HTTP routes: bootstrap, sessions, settings,
media, commands, sidebar state, static file serving, and token management.

Also houses shared HTTP utility functions used by both this module and
``websocket.py`` to avoid circular imports.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import mimetypes
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote, unquote, urlencode, urlsplit, urlunsplit

from loguru import logger
from websockets.datastructures import Headers
from websockets.http11 import Request as WsRequest
from websockets.http11 import Response

from kohaku.agent.browser_host import schedule_close_session_browser
from kohaku.agent.tools.exec_session import DEFAULT_PROCESS_OUTPUT_CHARS, MAX_OUTPUT_CHARS
from kohaku.bus.outbound_events import SessionUpdatedEvent, process_payload
from kohaku.command.builtin import builtin_command_palette
from kohaku.config.errors import ConfigLoadError
from kohaku.config.paths import get_media_dir, get_webui_dir
from kohaku.context_repo.catalog import CatalogRevisionConflictError
from kohaku.context_repo.manager import ContextRepoManager
from kohaku.context_repo.policy import ResourceAccessPolicy
from kohaku.cron.definition_store import DefinitionStoreConflictError
from kohaku.cron.occurrence_store import OccurrenceConflictError
from kohaku.cron.scheduler_store import SchedulerConflictError
from kohaku.cron.service import (
    CronDefinitionConflictError,
    CronDefinitionTokenRequiredError,
)
from kohaku.cron.session_turns import is_bound_cron_job
from kohaku.cron.types import CronJob, CronSchedule, cron_model_preset_unavailable
from kohaku.harness.registry import harness_capabilities
from kohaku.projects.dispatcher import DispatchError, WorkspaceConflictError
from kohaku.projects.export import ProjectExportTooLargeError
from kohaku.projects.lifecycle import LaunchHeldError
from kohaku.projects.model_routing import (
    ModelRoutingError,
    superagent_model_routing_payload,
    update_model_routing_settings,
)
from kohaku.projects.mutations import ProjectsMutationError, ProjectsMutationService
from kohaku.projects.projection import DEFAULT_OVERVIEW_LIMIT, MAX_OVERVIEW_LIMIT
from kohaku.projects.receipts import OperationPayloadConflictError
from kohaku.projects.request_limits import (
    MAX_SESSION_KEY_CHARS,
    mutation_payload_error,
)
from kohaku.projects.request_limits import ORIGIN_FIELD_LIMITS as _ORIGIN_FIELD_LIMITS
from kohaku.projects.shared_artifacts import (
    SharedArtifactAccessError,
    SharedArtifactValidationError,
)
from kohaku.projects.store import (
    ActiveAssignmentConflictError,
    CrossProjectReferenceError,
    RecordNotFoundError,
    RevisionConflictError,
    WorkStoreError,
    WorkStoreInvariantError,
)
from kohaku.projects.worktree import WorktreeDirtyError, WorktreeError, WorktreeInUseError
from kohaku.security.folder_grants import (
    FolderGrantsUnavailableError,
    GrantRevisionConflictError,
    NativeProcessesActiveError,
    NativeProcessesUnknownError,
)
from kohaku.security.folder_locations import FolderEditIncompleteError
from kohaku.security.workspace_access import WorkspaceScope
from kohaku.session.harness_binding import external_binding, is_external_harness
from kohaku.session.manager import JsonlSessionStore, SessionManager, SessionWriteConflict
from kohaku.session.recovery import RecoveryActionError, recovery_state_from_metadata
from kohaku.session.source_store import SavedSourceMetadata, SourceSnapshot, SourceState
from kohaku.triggers.local_types import LocalTrigger
from kohaku.webui.file_preview import (
    LocalFileOpenAction,
    WebUIFilePreviewError,
    file_preview_availability_payload,
    file_preview_payload,
    file_preview_reference,
    list_local_open_apps,
    open_local_file_preview_path,
    resolve_file_preview_path,
)
from kohaku.webui.gateway_tokens import GatewayTokenStore, token_response_payload
from kohaku.webui.generated_asset_index import (
    build_generated_asset_library_page,
    load_or_build_generated_asset_index,
)
from kohaku.webui.generated_assets import build_generated_assets_payload_from_groups
from kohaku.webui.home_history import (
    archive_matches,
    archived_keys,
    home_request,
    is_archived,
    project_home,
)
from kohaku.webui.http_utils import (
    accepts_gzip as _accepts_gzip,
)
from kohaku.webui.http_utils import (
    case_insensitive_header as _case_insensitive_header,
)
from kohaku.webui.http_utils import (
    combined_list_header as _combined_list_header,
)
from kohaku.webui.http_utils import (
    host_for_url as _host_for_url,
)
from kohaku.webui.http_utils import (
    http_error as _http_error,
)
from kohaku.webui.http_utils import (
    http_json_response as _http_json_response,
)
from kohaku.webui.http_utils import (
    http_response as _http_response,
)
from kohaku.webui.http_utils import (
    is_local_browser_request as _is_local_browser_request,
)
from kohaku.webui.http_utils import is_loopback_host as _is_loopback_host
from kohaku.webui.http_utils import (
    is_same_origin_request as _is_same_origin_request,
)
from kohaku.webui.http_utils import (
    is_trusted_proxy_authenticated_request as _is_trusted_proxy_authenticated_request,
)
from kohaku.webui.http_utils import (
    issue_route_secret_matches as _issue_route_secret_matches,
)
from kohaku.webui.http_utils import (
    normalize_config_path as _normalize_config_path,
)
from kohaku.webui.http_utils import (
    parse_query as _parse_query,
)
from kohaku.webui.http_utils import (
    parse_request_path as _parse_request_path,
)
from kohaku.webui.http_utils import (
    query_first as _query_first,
)
from kohaku.webui.http_utils import (
    safe_host_header as _safe_host_header,
)
from kohaku.webui.ingress_policy import WebUIIngressPolicy
from kohaku.webui.media_gateway import WebUIMediaGateway
from kohaku.webui.native_folder_picker import (
    NativeFolderPickerError,
    native_folder_picker_available,
    pick_native_folder,
)
from kohaku.webui.outbound_wire import (
    DELEGATED_CHILD_RUN_TOTAL_FIELDS,
    DELEGATED_CHILD_RUN_TOTAL_STATES,
    ExternalApprovalWirePayload,
    delegated_child_display_fields,
    delegated_child_run_total,
)
from kohaku.webui.session_artifacts import (
    SessionArtifactKind,
    build_session_artifacts_payload,
    load_or_build_session_artifacts_index,
    resolve_session_artifact_path,
)
from kohaku.webui.session_automations import (
    all_automations_payload,
    serialize_automation_jobs,
    session_automation_jobs,
    session_automations_payload,
)
from kohaku.webui.session_context import session_context_payload
from kohaku.webui.session_identity import (
    is_valid_webui_chat_id,
    is_webui_session_key,
    webui_chat_id,
)
from kohaku.webui.session_list_index import (
    HAS_HISTORY_FIELD,
    WEBUI_SESSION_INDEX_INTERNAL_FIELDS,
    indexed_workspace_scope,
    list_webui_sessions,
)
from kohaku.webui.session_processes import is_process_id
from kohaku.webui.sidebar_state import (
    read_webui_sidebar_state,
    write_webui_sidebar_state,
)
from kohaku.webui.skills_api import (
    SkillManagementError,
    delete_webui_skill,
    set_webui_skill_enabled,
    webui_skill_detail_payload,
    webui_skills_payload,
)
from kohaku.webui.skills_marketplace import (
    SkillsMarketplaceError,
    install_marketplace_skill,
    marketplace_skill_trends,
    search_marketplace_skills,
    trending_marketplace_skills,
)
from kohaku.webui.transcript import (
    WEBUI_TRANSCRIPT_SCHEMA_VERSION,
    HistoryWindowError,
    build_webui_thread_response,
    delete_webui_transcript_result,
    read_transcript_lines,
    read_transcript_lines_for_preview,
    replay_transcript_to_ui_messages,
    webui_transcript_signature,
)
from kohaku.webui.workspace_changes import (
    WorkspaceChangesError,
    workspace_change_diff,
    workspace_changes,
)
from kohaku.webui.workspace_changes import parse_scope as parse_workspace_changes_scope
from kohaku.webui.workspaces import (
    RepositoryInUseError,
    WebUIWorkspaceController,
    WorkspaceGrantReceipt,
)

_SLOW_WEBUI_HTTP_LOG_MS = 1_000
_WEBUI_MUTATION_PAYLOAD_ATTR = "_nanobot_webui_mutation_payload"
_WEBUI_MUTATION_REQUEST_ATTR = "_nanobot_webui_mutation_request"
_WEBUI_EXPECTED_SOURCE_BINDING_ATTR = "_nanobot_webui_expected_source_binding"

# Chips in assistant text often use a path relative to the folder the agent was
# working in (for example `characters/Sena.md`), which is not relative to the
# session workspace. Resolve those against absolute paths the transcript already
# references, so a linked file opens exactly as the conversation named it.
_PREVIEW_ABSOLUTE_PATH_RE = re.compile(
    r"/(?:home|tmp|var|opt|srv|mnt|root|media|Users|Volumes)/[^\"\\\r\n\t]+"
)
_PREVIEW_PATH_CACHE_TTL_S = 60.0
_PREVIEW_PATH_CACHE_MAX = 8
_PREVIEW_PATH_LIMIT = 20_000
_preview_path_cache: dict[
    str, tuple[float, tuple[tuple[str, int, int], ...], tuple[str, ...]]
] = {}
_preview_path_lock = threading.Lock()


def _transcript_absolute_paths(session_key: str) -> tuple[str, ...]:
    now = time.monotonic()
    signature = webui_transcript_signature(session_key)
    with _preview_path_lock:
        cached = _preview_path_cache.get(session_key)
        if (
            cached is not None
            and cached[1] == signature
            and now - cached[0] < _PREVIEW_PATH_CACHE_TTL_S
        ):
            return cached[2]
    seen: dict[str, int] = {}
    sequence = 0
    try:
        for record in read_transcript_lines(session_key):
            blob = json.dumps(record, ensure_ascii=False)
            for match in _PREVIEW_ABSOLUTE_PATH_RE.findall(blob):
                raw_candidate = match.rstrip(".,;:)]}'\"")
                cleaned = re.sub(
                    r"\s+\(\d[\d,.\s]*(?:bytes?|kb|mb|gb|b)\)\s*$",
                    "",
                    raw_candidate,
                    flags=re.IGNORECASE,
                ).rstrip(".,;:)]}'\"")
                for candidate in (cleaned, raw_candidate):
                    if 3 < len(candidate) <= 4096:
                        sequence += 1
                        seen[candidate] = sequence
                    if len(seen) >= _PREVIEW_PATH_LIMIT:
                        break
    except Exception:
        seen = {}
    paths = tuple(
        sorted(seen, key=lambda candidate: seen[candidate], reverse=True)
    )
    with _preview_path_lock:
        _preview_path_cache[session_key] = (now, signature, paths)
        if len(_preview_path_cache) > _PREVIEW_PATH_CACHE_MAX:
            oldest = min(_preview_path_cache, key=lambda key: _preview_path_cache[key][0])
            _preview_path_cache.pop(oldest, None)
    return paths


def _resolve_relative_preview_path(session_key: str, raw_path: str) -> str | None:
    relative = raw_path.strip()
    if not relative or relative.startswith(("/", "~")):
        return None
    relative = relative.lstrip("./").replace("\\", "/")
    parts = [part for part in relative.split("/") if part not in ("", ".")]
    if not parts or ".." in parts or len(relative) > 512:
        return None
    normalized = "/".join(parts)
    matches = [
        candidate
        for candidate in _transcript_absolute_paths(session_key)
        if candidate.endswith("/" + normalized)
    ]
    # Several paths can share a basename (a stale /tmp copy and the real file).
    # Prefer the most recently referenced path that still exists on disk.
    for candidate in matches:
        try:
            if Path(candidate).is_file():
                return candidate
        except OSError:
            continue
    return None

_NO_STORE_HEADERS = [("Cache-Control", "no-store")]

WEBSOCKET_MUTATION_ROUTES = {
    "mobile.push": "/api/mobile/push",
    "automation.enable": "/api/webui/automations/enable",
    "automation.disable": "/api/webui/automations/disable",
    "automation.delete": "/api/webui/automations/delete",
    "automation.run": "/api/webui/automations/run",
    "automation.update": "/api/webui/automations/update",
    "skill.install": "/api/webui/skills/install",
    "skill.update": "/api/webui/skills/update",
    "skill.delete": "/api/webui/skills/delete",
    "home.clear": "/api/webui/home/clear",
    "home.claim": "/api/webui/home/claim",
    "sidebar.update": "/api/webui/sidebar-state/update",
    "workspace.pick_folder": "/api/workspaces/pick-folder",
    "workspace.grant.upsert": "/api/workspaces/grants/upsert",
    "workspace.grant.revoke": "/api/workspaces/grants/revoke",
    "workspace.access.add_folder": "/api/workspaces/access/add-folder",
    "workspace.access.resolve": "/api/workspaces/access/resolve",
    "workspace.access.continue": "/api/workspaces/access/continue",
    "workspace.access.cancel": "/api/workspaces/access/cancel",
    "workspace.access.allow_once": "/api/workspaces/access/allow-once",
    "workspace.access.mode.set": "/api/workspaces/access/mode",
    "workspace.access.prepare_full": "/api/workspaces/access/prepare-full",
    "workspace.folder.edit": "/api/workspaces/folders/edit",
    "workspace.directories.resolve": "/api/workspace-directories/resolve",
    "repository.remember": "/api/repositories/remember",
    "repository.forget": "/api/repositories/forget",
    "repository.discover": "/api/repositories/discover",
    "recovery.continue": "/api/webui/recovery/continue",
    "recovery.dismiss": "/api/webui/recovery/dismiss",
    "settings.agent.update": "/api/settings/update",
    "settings.model_configuration.create": "/api/settings/model-configurations/create",
    "settings.model_configuration.update": "/api/settings/model-configurations/update",
    "settings.model_configuration.delete": "/api/settings/model-configurations/delete",
    "settings.model_configuration.migrate": "/api/settings/model-configurations/migrate",
    "settings.model_call_order.update": "/api/settings/model-call-order/update",
    "settings.provider_model.toggle": "/api/settings/provider-models/toggle",
    "settings.provider.update": "/api/settings/provider/update",
    "settings.provider.create": "/api/settings/provider/create",
    "settings.provider.delete": "/api/settings/provider/delete",
    "settings.provider.oauth_login": "/api/settings/provider/oauth-login",
    "settings.provider.oauth_complete": "/api/settings/provider/oauth-login/complete",
    "settings.provider.oauth_logout": "/api/settings/provider/oauth-logout",
    "settings.web_search.update": "/api/settings/web-search/update",
    "settings.api_service.start": "/api/settings/api-service/start",
    "settings.api_service.stop": "/api/settings/api-service/stop",
    "settings.image_generation.update": "/api/settings/image-generation/update",
    "settings.transcription.update": "/api/settings/transcription/update",
    "settings.transcription.local_install": "/api/settings/transcription/local/install",
    "settings.network_safety.update": "/api/settings/network-safety/update",
    "settings.cli_app.install": "/api/settings/cli-apps/install",
    "settings.cli_app.update": "/api/settings/cli-apps/update",
    "settings.cli_app.uninstall": "/api/settings/cli-apps/uninstall",
    "settings.cli_app.test": "/api/settings/cli-apps/test",
    "settings.feature.enable": "/api/settings/nanobot-features/enable",
    "settings.feature.disable": "/api/settings/nanobot-features/disable",
    "settings.channel.validate": "/api/settings/channels/validate",
    "settings.channel.configure": "/api/settings/channels/configure",
    "settings.pairing.approve": "/api/settings/pairing/approve",
    "settings.pairing.deny": "/api/settings/pairing/deny",
    "settings.remote_access.enable": "/api/settings/remote-access/enable",
    "settings.remote_access.revoke": "/api/settings/remote-access/revoke",
    "settings.remote_access.pairing.start": "/api/settings/remote-access/pairing/start",
    "settings.remote_access.pairing.approve": "/api/settings/remote-access/pairing/approve",
    "settings.remote_access.pairing.deny": "/api/settings/remote-access/pairing/deny",
    "settings.remote_access.pairing.cancel": "/api/settings/remote-access/pairing/cancel",
    "settings.remote_access.pairing.renew": "/api/settings/remote-access/pairing/renew",
    "settings.mcp.enable": "/api/settings/mcp-presets/enable",
    "settings.mcp.disable": "/api/settings/mcp-presets/disable",
    "settings.mcp.remove": "/api/settings/mcp-presets/remove",
    "settings.mcp.test": "/api/settings/mcp-presets/test",
    "settings.mcp.reconnect": "/api/settings/mcp-presets/reconnect",
    "settings.mcp.custom": "/api/settings/mcp-presets/custom",
    "settings.mcp.import": "/api/settings/mcp-presets/import",
    "settings.mcp.import_cursor": "/api/settings/mcp-presets/import-cursor",
    "settings.mcp.tools": "/api/settings/mcp-presets/tools",
    "settings.mcp.oauth_start": "/api/settings/mcp-oauth/start",
    "settings.mcp.oauth_complete": "/api/settings/mcp-oauth/complete",
    "settings.mcp.oauth_cancel": "/api/settings/mcp-oauth/cancel",
    "settings.superagent.model_routing.update": "/api/settings/superagent/model-routing",
    "questions.reply": "/api/questions/reply",
    "mcp.change.reply": "/api/mcp-changes/reply",
    "board.change": "/api/board/change",
    "desktop.notify": "/api/desktop/notify",
    "file_preview.open": "/api/file-preview/open",
    "projects.project.create": "/api/projects/create",
    "projects.assignment.attach": "/api/projects/assignments/attach",
    "projects.assignment.end": "/api/projects/assignments/end",
    "projects.assignment.archive": "/api/projects/assignments/archive",
    "projects.assignment.reconnect": "/api/projects/assignments/reconnect",
    "projects.artifact.share": "/api/projects/artifacts/share",
    "projects.creation.preview": "/api/projects/creation/preview",
    "projects.creation.confirm": "/api/projects/creation/confirm",
    "projects.creation.reconcile": "/api/projects/creation/reconcile",
    "projects.dispatch.confirm": "/api/projects/dispatch/confirm",
    "projects.dispatch.withdraw": "/api/projects/dispatch/withdraw",
    "projects.launch.abandon": "/api/projects/launch/abandon",
    "projects.worktree.discard": "/api/projects/worktree/discard",
    "projects.worktree.remove": "/api/projects/worktree/remove",
    "projects.artifact.revoke": "/api/projects/artifacts/revoke",
    "projects.project.purge": "/api/projects/purge",
}

_PROJECTS_MUTATION_ACTION_PATHS: dict[str, str] = {
    "projects.project.create": "/api/projects/create",
    "projects.assignment.attach": "/api/projects/assignments/attach",
    "projects.assignment.end": "/api/projects/assignments/end",
    "projects.assignment.archive": "/api/projects/assignments/archive",
    "projects.assignment.reconnect": "/api/projects/assignments/reconnect",
    "projects.artifact.share": "/api/projects/artifacts/share",
    "projects.creation.preview": "/api/projects/creation/preview",
    "projects.creation.confirm": "/api/projects/creation/confirm",
    "projects.creation.reconcile": "/api/projects/creation/reconcile",
    "projects.dispatch.confirm": "/api/projects/dispatch/confirm",
    "projects.dispatch.withdraw": "/api/projects/dispatch/withdraw",
    "projects.launch.abandon": "/api/projects/launch/abandon",
    "projects.worktree.discard": "/api/projects/worktree/discard",
    "projects.worktree.remove": "/api/projects/worktree/remove",
    "projects.artifact.revoke": "/api/projects/artifacts/revoke",
    "projects.project.purge": "/api/projects/purge",
}
_PROJECTS_MUTATION_PATHS = frozenset(_PROJECTS_MUTATION_ACTION_PATHS.values())
_PROJECTS_PATH_TO_ACTION = {
    path: action for action, path in _PROJECTS_MUTATION_ACTION_PATHS.items()
}
_SUPERAGENT_MODEL_ROUTING_ACTION = "settings.superagent.model_routing.update"
_SUPERAGENT_MODEL_ROUTING_PATH = "/api/settings/superagent/model-routing"
_WEBUI_MUTATION_ACTION_PATHS = WEBSOCKET_MUTATION_ROUTES

_LOCAL_ONLY_WEBUI_MUTATION_PATHS = frozenset({
    "/api/desktop/notify",
    "/api/file-preview/open",
    "/api/workspaces/pick-folder",
    "/api/workspaces/grants/upsert",
    "/api/workspaces/grants/revoke",
    "/api/workspaces/access/add-folder",
    "/api/workspaces/access/resolve",
    "/api/workspaces/access/continue",
    "/api/workspaces/access/cancel",
    "/api/workspaces/access/allow-once",
    "/api/workspaces/access/mode",
    "/api/workspaces/access/prepare-full",
    "/api/workspaces/folders/edit",
    "/api/repositories/remember",
    "/api/repositories/forget",
    "/api/repositories/discover",
    "/api/settings/remote-access/enable",
    "/api/settings/remote-access/pairing/start",
    "/api/settings/remote-access/pairing/pending",
    "/api/settings/remote-access/pairing/approve",
    "/api/settings/remote-access/pairing/deny",
    "/api/settings/remote-access/pairing/cancel",
    "/api/settings/remote-access/pairing/renew",
})


def attached_mobile_identity(connection: object) -> object | None:
    """Read mobile identity metadata explicitly attached to this connection."""
    try:
        attributes: Mapping[str, object] = vars(connection)
    except TypeError:
        return None
    return attributes.get("mobile_identity")


def _add_thread_harness_fields(
    data: dict[str, Any], snapshot: SourceSnapshot | None,
) -> None:
    data["harness_capabilities"] = harness_capabilities()
    if snapshot is None:
        return
    metadata = snapshot.header["metadata"]
    if (binding := external_binding(metadata)) is not None:
        data["harness_binding"] = binding.payload()
    if (recovery := recovery_state_from_metadata(metadata)) is not None:
        data["recovery_state"] = recovery


def _typed_owner_identity(connection: Any) -> Any | None:
    """Return a real owner-scoped mobile identity, never a loose mock."""
    identity = getattr(connection, "mobile_identity", None)
    if identity is None:
        return None
    installation_id = getattr(identity, "installation_id", None)
    scopes = getattr(identity, "scopes", None)
    if not isinstance(installation_id, str) or not installation_id:
        return None
    if not isinstance(scopes, (tuple, list, set, frozenset)):
        return None
    return identity if "owner" in scopes else None


_OWNER_DELEGATED_LOCAL_PATHS = frozenset({
    "/api/workspaces/grants/upsert",
    "/api/workspaces/grants/revoke",
    "/api/workspaces/access/prepare-full",
    "/api/workspaces/access/mode",
    "/api/workspaces/access/add-folder",
    "/api/workspaces/access/resolve",
    "/api/workspaces/access/continue",
    "/api/workspaces/access/cancel",
    "/api/workspaces/access/allow-once",
    "/api/workspaces/folders/edit",
    "/api/repositories/remember",
    "/api/repositories/forget",
    "/api/repositories/discover",
})

_OWNER_PERMISSION_HANDLED_ACTIONS = frozenset({
    "workspace.grant.upsert",
    "workspace.access.prepare_full",
    "workspace.access.mode.set",
})


@dataclass(frozen=True)
class WebUIMutationAuthorizationFailure:
    status: int
    message: str


def _require_payload_keys(payload: dict[str, Any], expected: set[str]) -> None:
    if set(payload) != expected:
        raise ValueError("management payload has missing or unexpected fields")

_WEBUI_CHANNEL_CONNECT_ACTIONS = {
    "settings.channel.connect.start": "start",
    "settings.channel.connect.poll": "poll",
    "settings.channel.connect.cancel": "cancel",
}

# Fix for #5190: On Windows, mimetypes.guess_type() reads the registry key
# HKEY_CLASSES_ROOT\.js\Content Type, which is commonly set to 'text/plain'
# because .js is associated with Windows Script Host rather than web JavaScript.
# That registry value overrides Python's built-in mapping and causes browsers to
# reject ES module scripts with:
#   Failed to load module script: Expected a JavaScript-or-Wasm module script
#   but the server responded with a MIME type of "text/plain".
# We explicitly register correct MIME types for common web static assets here
# (module-import time) so all callers of mimetypes.guess_type() in this process
# benefit, regardless of host registry configuration.
_MIME_FIXES: dict[str, str] = {
    ".js":    "application/javascript",
    ".mjs":   "application/javascript",
    ".css":   "text/css",
    ".html":  "text/html",
    ".json":  "application/json",
    ".svg":   "image/svg+xml",
    ".wasm":  "application/wasm",
}

for _ext, _ctype in _MIME_FIXES.items():
    mimetypes.add_type(_ctype, _ext, strict=True)


if TYPE_CHECKING:
    from kohaku.agent.stop_target import StopTargetReader
    from kohaku.agent.tools.exec_session import ProcessOutputSnapshot, ProcessSnapshot
    from kohaku.bus.outbound_events import RunState
    from kohaku.bus.queue import MessageBus
    from kohaku.channels.websocket.runtime import WebSocketConfig
    from kohaku.cron.service import CronService
    from kohaku.projects.invalidation import ProjectsInvalidationCoordinator
    from kohaku.projects.projection import ProjectsReadProjection
    from kohaku.remote.push import AndroidPush
    from kohaku.session.workspace_access_recovery import WorkspaceAccessRecoveryOwner
    from kohaku.triggers.local_store import LocalTriggerStore
    from kohaku.webui.mcp_cards import McpChangeCards
    from kohaku.webui.settings_services import WebUISettingsServices

def _decode_api_key(raw_key: str) -> str | None:
    key = unquote(raw_key)
    _api_key_re = re.compile(r"^[A-Za-z0-9_:.-]{1,128}$")
    if _api_key_re.match(key) is None:
        return None
    return key


def _mutation_payload(request: WsRequest) -> dict[str, Any] | None:
    payload = getattr(request, _WEBUI_MUTATION_PAYLOAD_ATTR, None)
    if not isinstance(payload, dict):
        return None
    return cast(dict[str, Any], payload)


def _request_query(request: WsRequest) -> dict[str, list[str]]:
    payload = _mutation_payload(request)
    if payload is None:
        return _parse_query(request.path)
    query: dict[str, list[str]] = {}
    for key, value in payload.items():
        if not key:
            continue
        if isinstance(value, bool):
            text = "true" if value else "false"
        elif value is None:
            text = ""
        elif isinstance(value, (dict, list)):
            text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        else:
            text = str(value)
        query[key] = [text]
    return query


def _default_model_name_from_config(config_path: Path | None = None) -> str | None:
    try:
        from kohaku.config.loader import load_config
        model = load_config(config_path).resolve_preset().model.strip()
        return model or None
    except Exception as e:
        logger.debug("bootstrap model_name could not load from config: {}", e)
        return None


def _resolve_bootstrap_model_name(
    runtime_name: Callable[[], str | None] | None,
    config_path: Path | None = None,
) -> str:
    if runtime_name is not None:
        try:
            raw = runtime_name()
        except Exception as e:
            logger.debug("bootstrap runtime model resolver failed: {}", e)
        else:
            if isinstance(raw, str):
                stripped = raw.strip()
                if stripped:
                    return stripped
    return _default_model_name_from_config(config_path) or ""


# ---------------------------------------------------------------------------
# GatewayHTTPHandler
# ---------------------------------------------------------------------------


# One thread response stays within this budget by paging, not by trimming.
THREAD_PROJECTION_BUDGET_BYTES = 1_500_000
_CHILD_ASSIGNMENT_MAX_CHARS = 100_000
_CHILD_FINISHED_STATES = frozenset({"completed", "failed", "uncertain", "stopped", "refused"})

_MOBILE_COMMAND_NAMES = frozenset({
    "/new",
    "/clear",
    "/compact",
    "/stop",
    "/status",
    "/model",
    "/history",
    "/goal",
    "/skill",
    "/help",
})


def _filter_mobile_commands(payload: dict[str, Any]) -> dict[str, Any]:
    commands = payload.get("commands")
    if not isinstance(commands, list):
        return payload
    filtered: list[dict[str, Any]] = []
    for command in cast(list[Any], commands):
        if not isinstance(command, dict):
            continue
        typed = cast(dict[str, Any], command)
        if typed.get("command") in _MOBILE_COMMAND_NAMES:
            filtered.append(typed)
    return {**payload, "commands": filtered}


def _delete_chat_data(
    handler: GatewayHTTPHandler, decoded_key: str, *, expected_source: SourceState | None = None,
) -> dict[str, Any]:
    assert handler.session_manager is not None
    if expected_source is None:
        draft_deleted = handler.workspaces.discard_draft_scope(decoded_key)
        session_deleted = handler.session_manager.delete_session(decoded_key)
    else:
        session_deleted = handler.session_manager.delete_session(decoded_key, expected_source=expected_source)
        if not session_deleted:
            return {"deleted": False, "complete": False, "remaining": []}
        draft_deleted = handler.workspaces.discard_draft_scope(decoded_key)
    transcript = delete_webui_transcript_result(decoded_key)
    deleted = bool(draft_deleted or session_deleted or transcript.deleted)
    if deleted:
        schedule_close_session_browser(decoded_key)
    return {
        "deleted": deleted,
        "complete": transcript.complete,
        "remaining": list(transcript.remaining),
    }


class GatewayHTTPHandler:
    """Handles all HTTP routes served alongside the WebSocket endpoint.

    Routes HTTP requests and delegates stateful work to explicit gateway
    services owned by the composition layer.
    """

    android_push: AndroidPush | None = None
    run_state_for_key: Callable[[str], RunState | None] | None = None

    def __init__(
        self,
        *,
        config: WebSocketConfig,
        session_manager: SessionManager | None,
        static_dist_path: Path | None,
        runtime_model_name: Callable[[], str | None] | None,
        runtime_surface: str,
        runtime_capabilities_overrides: dict[str, Any] | None,
        bus: MessageBus,
        tokens: GatewayTokenStore,
        media: WebUIMediaGateway,
        ingress: WebUIIngressPolicy,
        workspaces: WebUIWorkspaceController,
        settings: WebUISettingsServices,
        skills_workspace_path: Path,
        context_manager: ContextRepoManager | None = None,
        resource_policy: ResourceAccessPolicy | None = None,
        default_restrict_to_workspace: bool = False,
        disabled_skills: set[str] | None = None,
        cron_service: CronService | None = None,
        local_trigger_store: LocalTriggerStore | None = None,
        cron_pending_job_ids: Callable[[str], set[str]] | None = None,
        local_trigger_pending_ids: Callable[[str], set[str]] | None = None,
        channel_feature_action: Callable[..., Any] | None = None,
        channel_runtime_status: Callable[[], dict[str, Any]] | None = None,
        mcp_runtime_status: Callable[[], Mapping[str, str]] | None = None,
        mcp_reload: Callable[[], Awaitable[dict[str, Any]]] | None = None,
        skill_state_action: Callable[[set[str]], None] | None = None,
        recovery_action: (
            Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]] | None
        ) = None,
        stop_target_for_key: StopTargetReader | None = None,
        run_state_for_key: Callable[[str], RunState | None] | None = None,
        list_session_processes: Callable[[str], Awaitable[list[ProcessSnapshot]]] | None = None,
        read_session_process_output: Callable[[str, str, int], Awaitable[ProcessOutputSnapshot | None]] | None = None,
        projects_projection: ProjectsReadProjection | None = None,
        projects_mutations: ProjectsMutationService | None = None,
        projects_unavailable_detail: str | None = None,
        projects_invalidator: ProjectsInvalidationCoordinator | None = None,
        log: Any = logger,
    ) -> None:
        self.config = config
        from kohaku.agent.questions import AskUserTool
        from kohaku.board import Board
        from kohaku.board.tools import Grants

        self.questions: AskUserTool | None = None
        self.mcp_cards: McpChangeCards | None = None
        self.board: Board | None = None
        self.board_grants: Grants = {}
        self.session_manager = session_manager
        self._desktop_notification_lock = threading.Lock()
        self._desktop_notification_ids: dict[str, int] = {}
        self.static_dist_path = static_dist_path
        self.runtime_model_name = runtime_model_name
        self.bus = bus
        self.tokens = tokens
        self.media = media
        self.ingress = ingress
        self.workspaces = workspaces
        self.workspace_access_recovery: WorkspaceAccessRecoveryOwner | None = None
        if session_manager is not None:
            from kohaku.session.workspace_access_recovery import WorkspaceAccessRecoveryOwner

            self.workspace_access_recovery = WorkspaceAccessRecoveryOwner(
                session_manager,
                workspaces,
                bus,
            )
        self.settings = settings
        if session_manager is not None:
            settings.config.on_remote_device_revoked = (
                lambda installation_id: session_manager.desktop_permissions.clear_remote_full_consents(
                    installation_id=installation_id,
                )
            )
        from kohaku.webui.workspace_directories import WorkspaceDirectoryBrowser

        self.directory_browser = WorkspaceDirectoryBrowser(
            lambda: self.settings.config.load().remote_access.directory_browser
        )
        self.skills_workspace_path = skills_workspace_path
        self.skills_context_manager = context_manager or ContextRepoManager()
        self.skills_resource_policy = resource_policy or ResourceAccessPolicy(
            workspace=skills_workspace_path,
            context_manager=self.skills_context_manager,
            restrict_to_workspace=default_restrict_to_workspace,
            folder_grants=(
                workspaces.grant_store.view
                if workspaces.grant_store is not None
                else None
            ),
            sandbox_default=workspaces.grant_store is not None,
        )
        self.disabled_skills: set[str] = (
            disabled_skills if disabled_skills is not None else set()
        )
        self.skill_state_action = skill_state_action
        self.recovery_action = recovery_action
        self.stop_target_for_key = stop_target_for_key
        self.run_state_for_key = run_state_for_key
        self.list_session_processes = list_session_processes
        self.read_session_process_output = read_session_process_output
        self.projects_projection = projects_projection
        self.projects_mutations = projects_mutations
        self.home_candidates: dict[Any, str] = {}
        self.projects_unavailable_detail = projects_unavailable_detail
        self.projects_invalidator = projects_invalidator
        self.live_approvals_for_key: Callable[[str], list[ExternalApprovalWirePayload]] | None = None
        self._skill_install_lock = asyncio.Lock()
        self._folder_picker_lock = asyncio.Lock()
        self.cron_service = cron_service
        self.local_trigger_store = local_trigger_store
        self.cron_pending_job_ids = cron_pending_job_ids
        self.local_trigger_pending_ids = local_trigger_pending_ids
        self._log = log
        self._runtime_surface = runtime_surface
        self.owner_permission_adapter: Any | None = None
        self.owner_audit_client: Any | None = None
        self.mobile_revalidator: Callable[[Any], Awaitable[bool]] | None = None

        from kohaku.webui.settings_api import runtime_capabilities as _rc
        from kohaku.webui.settings_routes import WebUISettingsRouter

        self._capabilities = _rc(runtime_surface, runtime_capabilities_overrides or {})
        self.settings_routes = WebUISettingsRouter(
            settings=settings,
            bus=bus,
            logger=self._log,
            check_api_token=self.check_api_token,
            parse_query=_parse_query,
            json_response=_http_json_response,
            error_response=_http_error,
            runtime_surface=runtime_surface,
            runtime_capabilities=self._capabilities,
            channel_feature_action=channel_feature_action,
            channel_runtime_status=channel_runtime_status,
            mcp_runtime_status=mcp_runtime_status,
            mcp_reload=mcp_reload,
            mcp_oauth_redirect_uri=self._mcp_oauth_redirect_uri,
        )

    def mobile_read_payload(self) -> dict[str, Any]:
        """Return the projection used by the authenticated mobile read edge."""
        if self.session_manager is None:
            return {"sessions": []}
        return self._sessions_list_payload()

    def mobile_model_settings_payload(self) -> dict[str, Any]:
        """Return only the model-selection projection the mobile composer needs.

        The phone is not a settings administrator: providers, credentials and
        mutation controls are deliberately absent.
        """
        from kohaku.webui.settings_api import settings_payload

        payload = self.settings.read(settings_payload, surface="mobile")
        raw_providers = payload.get("providers")
        providers: list[dict[str, Any]] = []
        if isinstance(raw_providers, list):
            for raw_provider in cast(list[Any], raw_providers):
                if not isinstance(raw_provider, dict):
                    continue
                provider = cast(dict[str, Any], raw_provider)
                providers.append(
                    {
                        "name": provider.get("name"),
                        "label": provider.get("label"),
                        "configured": bool(provider.get("configured")),
                    }
                )
        return {
            "agent": payload.get("agent") if isinstance(payload.get("agent"), dict) else {},
            "model_presets": payload.get("model_presets")
            if isinstance(payload.get("model_presets"), list)
            else [],
            "model_call_order": payload.get("model_call_order")
            if isinstance(payload.get("model_call_order"), list)
            else [],
            "model_call_order_editable": False,
            "providers": providers,
        }

    def mobile_workspaces_payload(self, *, owner: bool = False) -> dict[str, Any]:
        """Return workspace metadata; owner devices may manage server grants.

        A legacy chat-only device keeps the read-only projection. The native
        OS folder picker is never advertised to a remote owner; M37's server
        directory browser is the selection surface.
        """
        return self.workspaces.payload(
            controls_available=owner,
            folder_picker_available=False,
            management_available=owner,
        )

    async def mobile_api_payload(
        self,
        path: str,
        *,
        owner: bool = False,
        installation_id: str = "",
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch one allowlisted mobile chat read through the local handler.

        A legacy chat-only device keeps the filtered slash palette; owners see all.
        """
        request = WsRequest(path, Headers())
        setattr(request, "_nanobot_trusted_proxy_authenticated", True)
        if owner and installation_id:
            setattr(request, "_nanobot_owner_installation", installation_id)
        setattr(request, "_projects_mobile_read_owner", owner)
        response = await self.dispatch(None, request, internal=True)
        if response is None:
            return 404, {"error": "not_found"}
        body: Any
        try:
            body = json.loads(response.body) if response.body else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 502, {"error": "invalid_response"}
        if not isinstance(body, dict):
            return 502, {"error": "invalid_response"}
        payload = cast(dict[str, Any], body)
        if path == "/api/commands" and not owner:
            payload = _filter_mobile_commands(payload)
        return response.status_code, payload

    async def mobile_feature_payload(
        self,
        path: str,
        identity: Any | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch one owner-allowlisted standard read route.

        The operation registry has already bounded the path; this method keeps
        the standard handler authoritative and never constructs native authority.
        """
        request = WsRequest(path, Headers())
        setattr(request, "_nanobot_trusted_proxy_authenticated", True)
        if identity is not None:
            installation = getattr(identity, "installation_id", None)
            if isinstance(installation, str) and installation:
                setattr(request, "_nanobot_owner_installation", installation)
        response = await self.dispatch(None, request, internal=True)
        if response is None:
            return 404, {"error": "not_found"}
        body: Any
        try:
            body = json.loads(response.body) if response.body else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 502, {"error": "invalid_response"}
        if not isinstance(body, dict):
            return 502, {"error": "invalid_response"}
        return response.status_code, cast(dict[str, Any], body)

    async def mobile_standard_payload(
        self,
        identity: Any,
        method: str,
        raw_path: str,
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch one authenticated standard read through the desktop handlers."""
        if method != "GET":
            return 405, {"error": "method_not_allowed"}
        if not getattr(identity, "is_owner", False):
            return 403, {"error": "owner_required"}
        from kohaku.remote.operations import load_registry

        try:
            spec = load_registry().match_read(raw_path)
        except Exception:
            spec = None
        if spec is None or not spec.enabled:
            return 400, {"error": "path_not_allowed"}
        request = WsRequest(raw_path, Headers())
        setattr(request, "_nanobot_trusted_proxy_authenticated", True)
        installation = getattr(identity, "installation_id", None)
        if isinstance(installation, str) and installation:
            setattr(request, "_nanobot_owner_installation", installation)
        response = await self.dispatch(None, request, internal=True)
        if response is None:
            return 404, {"error": "not_found"}
        try:
            body: Any = json.loads(response.body) if response.body else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 502, {"error": "invalid_response"}
        if not isinstance(body, dict):
            return 502, {"error": "invalid_response"}
        if (
            spec.max_response_bytes is not None
            and len(json.dumps(body, ensure_ascii=False).encode("utf-8"))
            > spec.max_response_bytes
        ):
            return 413, {"error": "response_too_large"}
        return response.status_code, cast(dict[str, Any], body)

    async def read_mobile_thread(
        self,
        key: str,
        query: dict[str, list[str]],
        *,
        owner: bool,
    ) -> tuple[int, dict[str, Any]]:
        """Project the thread in a worker and read its Stop target on the owning loop."""
        snapshot: SourceSnapshot | None = None
        run_state_key: str | None = None

        def defer_stop_target(
            _key: str, *, source_snapshot: SourceSnapshot | None = None,
        ) -> None:
            nonlocal snapshot
            snapshot = source_snapshot

        def defer_run_state(session_key: str) -> None:
            nonlocal run_state_key
            run_state_key = session_key

        read_stop_target = self.stop_target_for_key
        status, payload = await asyncio.to_thread(
            self.mobile_thread_payload, key, query, owner=owner,
            stop_target_reader=defer_stop_target if read_stop_target is not None else None,
            run_state_reader=defer_run_state if self.run_state_for_key is not None else None,
        )
        if status == 200 and snapshot is not None and read_stop_target is not None:
            payload["stop_target"] = read_stop_target(snapshot.state.session_key, source_snapshot=snapshot)
        if status == 200 and run_state_key is not None and self.run_state_for_key is not None:
            payload["run_state"] = self.run_state_for_key(run_state_key)
        if status == 200 and owner and run_state_key is not None and self.live_approvals_for_key is not None:
            payload["pending_approvals"] = self.live_approvals_for_key(run_state_key)
        return status, payload

    def mobile_thread_payload(
        self,
        key: str,
        query: dict[str, list[str]],
        *,
        owner: bool = False,
        stop_target_reader: StopTargetReader | None = None,
        run_state_reader: Callable[[str], RunState | None] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Project the requested thread view after the mobile edge checks scope."""
        if is_archived(key) and (
            not owner or self.session_manager is None or not archive_matches(self.session_manager, key)
        ):
            return 404, {"error": "session not found"}
        suffix = f"?{urlencode(query, doseq=True)}" if query else ""
        path = f"/api/sessions/{quote(key, safe='')}/webui-thread{suffix}"
        request = WsRequest(path, Headers())
        setattr(request, "_nanobot_trusted_proxy_authenticated", True)
        response = self._handle_webui_thread_get(
            request,
            key,
            allow_remote_permissions=True,
            remote_owner=owner,
            stop_target_reader=stop_target_reader,
            run_state_reader=run_state_reader,
        )
        try:
            body = json.loads(response.body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            if response.status_code >= 400:
                # The desktop handler uses plain-text errors. Preserve their
                # status through the bridge, especially missing/revoked reads.
                return response.status_code, {"error": response.body.decode("utf-8", "replace")}
            return 502, {"error": "invalid_thread_payload"}
        if not isinstance(body, dict):
            return 502, {"error": "invalid_thread_payload"}
        return response.status_code, cast(dict[str, Any], body)

    async def mobile_delegated_children_payload(
        self,
        key: str,
        query: dict[str, list[str]],
    ) -> tuple[int, dict[str, Any]]:
        """Return the authorized delegated-child read projection for mobile."""
        suffix = f"?{urlencode(query, doseq=True)}" if query else ""
        path = f"/api/sessions/{quote(key, safe='')}/delegated-children{suffix}"
        request = WsRequest(path, Headers())
        setattr(request, "_nanobot_trusted_proxy_authenticated", True)
        response = await asyncio.to_thread(
            self._build_delegated_children_response, request, key, self._live_stop_target(key),
        )
        try:
            body = json.loads(response.body)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 502, {"error": "invalid_delegated_children_payload"}
        if not isinstance(body, dict):
            return 502, {"error": "invalid_delegated_children_payload"}
        return response.status_code, cast(dict[str, Any], body)

    def workspace_controls_available(self, connection: Any) -> bool:
        return (
            _is_loopback_host(self.config.host)
            and _is_local_browser_request(connection, self._connection_headers(connection))
        )

    def workspace_folder_picker_available(
        self,
        connection: Any,
        request: WsRequest,
    ) -> bool:
        return (
            _is_loopback_host(self.config.host)
            and _is_local_browser_request(connection, request.headers)
            and native_folder_picker_available()
        )

    # -- Token management ---------------------------------------------------

    def check_api_token(self, request: WsRequest) -> bool:
        if getattr(request, "_nanobot_trusted_proxy_authenticated", False):
            return True
        return self.tokens.check_api_token(request)

    # -- Main dispatch ------------------------------------------------------

    async def dispatch(
        self,
        connection: Any,
        request: WsRequest,
        *,
        internal: bool = False,
    ) -> Any | None:
        """Route an HTTP request. Returns Response or None."""
        got, _ = _parse_request_path(request.path)
        started = time.perf_counter()
        response: Any | None = None
        setattr(
            request,
            "_nanobot_trusted_proxy_authenticated",
            internal
            or _is_trusted_proxy_authenticated_request(connection, request.headers, self.config),
        )

        try:
            if self._is_webui_mutation_path(got):
                method = str(getattr(request, "method", "GET") or "GET").upper()
                direct_post_allowed = (
                    got in _PROJECTS_MUTATION_PATHS or got == _SUPERAGENT_MODEL_ROUTING_PATH
                )
                if not direct_post_allowed or method != "POST":
                    return _http_error(
                        405,
                        "WebUI mutations require an authenticated WebSocket",
                    )
            response = await self._dispatch_resolved(connection, request, got)
            return response
        finally:
            self._log_slow_http(got, response, started)

    def authorize_webui_mutation(
        self,
        connection: Any,
        action: str,
        payload: dict[str, Any],
    ) -> WebUIMutationAuthorizationFailure | None:
        """Authorize the current socket for this action before cache admission or replay."""
        identity = attached_mobile_identity(connection)
        if action == "mobile.push":
            if not _typed_owner_identity(connection):
                return WebUIMutationAuthorizationFailure(403, "scope_denied")
            if len(json.dumps(payload).encode()) > 8192:
                return WebUIMutationAuthorizationFailure(413, "payload_too_large")
        if identity is not None:
            from kohaku.remote.edge import AccessIdentity
            from kohaku.remote.operations import mobile_mutation_allowed

            if not isinstance(identity, AccessIdentity):
                return WebUIMutationAuthorizationFailure(403, "scope_denied")
            if not mobile_mutation_allowed(identity.scopes, action):
                return WebUIMutationAuthorizationFailure(403, "scope_denied")
        path = self._webui_mutation_path(action, payload)
        if not isinstance(path, str):
            return None
        return self._authorize_local_webui_path(
            connection,
            self._connection_headers(connection),
            path,
        )

    def _authorize_local_webui_path(
        self,
        connection: Any,
        headers: Any,
        path: str,
    ) -> WebUIMutationAuthorizationFailure | None:
        if path not in _LOCAL_ONLY_WEBUI_MUTATION_PATHS:
            return None
        if path in _OWNER_DELEGATED_LOCAL_PATHS and _typed_owner_identity(connection):
            return None
        if (
            not _is_loopback_host(self.config.host)
            or not _is_local_browser_request(connection, headers)
        ):
            return WebUIMutationAuthorizationFailure(403, "local_ui_required")
        return None

    @staticmethod
    def _connection_headers(connection: Any) -> Headers:
        source_request = getattr(connection, "request", None)
        source_headers = getattr(source_request, "headers", None)
        if source_headers is None:
            return Headers()
        try:
            return Headers(source_headers.raw_items())
        except (AttributeError, TypeError):
            try:
                return Headers(source_headers)
            except TypeError:
                return Headers()

    async def dispatch_webui_mutation(
        self,
        connection: Any,
        action: str,
        payload: dict[str, Any],
        *,
        expected_source_binding: dict[str, object] | None = None,
        check_expected_source_binding: bool = False,
    ) -> Response:
        """Run one explicitly allowlisted mutation for an authenticated WebUI socket."""
        from kohaku.remote.edge import AccessIdentity

        raw_identity = attached_mobile_identity(connection)
        if raw_identity is not None:
            if not isinstance(raw_identity, AccessIdentity):
                return _http_error(403, "scope_denied")
            revalidate = getattr(self, "mobile_revalidator", None)
            if revalidate is None or not await revalidate(connection):
                return _http_error(403, "scope_denied")
        authorization = self.authorize_webui_mutation(connection, action, payload)
        if authorization is not None:
            return _http_error(authorization.status, authorization.message)
        path = self._webui_mutation_path(action, payload)
        if isinstance(path, Response):
            return path

        from kohaku.remote.permissions import ACTION_OPERATIONS

        if action in ACTION_OPERATIONS and action not in _OWNER_PERMISSION_HANDLED_ACTIONS:
            permission_failure = await self._authorize_owner_permission(
                connection,
                action,
                payload,
            )
            if permission_failure is not None:
                return permission_failure

        headers = self._connection_headers(connection)
        request = WsRequest(path, headers)
        setattr(request, "_nanobot_trusted_proxy_authenticated", True)
        setattr(request, _WEBUI_MUTATION_REQUEST_ATTR, True)
        identity = attached_mobile_identity(connection)
        installation = identity.installation_id if isinstance(identity, AccessIdentity) else None
        if installation:
            setattr(request, "_nanobot_owner_installation", installation)
        setattr(request, _WEBUI_MUTATION_PAYLOAD_ATTR, dict(payload))
        if check_expected_source_binding or expected_source_binding is not None:
            expected_binding = (
                dict(expected_source_binding)
                if expected_source_binding is not None
                else None
            )
            setattr(request, _WEBUI_EXPECTED_SOURCE_BINDING_ATTR, expected_binding)
        audit_client = getattr(self, "owner_audit_client", None)
        audit_installation = installation
        if audit_client is not None and audit_installation:
            try:
                await asyncio.to_thread(
                    audit_client.audit_event,
                    installation_id=audit_installation,
                    operation=action,
                    decision="attempted",
                    actor_installation_id=audit_installation,
                )
            except Exception:
                self._log.exception("owner audit pre-effect write failed")
                return _http_error(503, "audit_unavailable")
        try:
            if audit_installation:
                revalidate = getattr(self, "mobile_revalidator", None)
                if revalidate is None or not await revalidate(connection):
                    return _http_error(403, "scope_denied")
                authorization = self.authorize_webui_mutation(connection, action, payload)
                if authorization is not None:
                    return _http_error(authorization.status, authorization.message)
            response = await self._dispatch_resolved(connection, request, path)
        except asyncio.CancelledError:
            if (
                getattr(self, "owner_audit_client", None) is not None
                and audit_installation
            ):
                try:
                    getattr(self, "owner_audit_client").audit_event(
                        installation_id=audit_installation,
                        operation=action,
                        decision="failed",
                        actor_installation_id=audit_installation,
                    )
                except Exception:
                    self._log.debug("owner audit cancellation write failed", exc_info=True)
            raise
        except Exception:
            if (
                getattr(self, "owner_audit_client", None) is not None
                and audit_installation
            ):
                try:
                    await asyncio.to_thread(
                        getattr(self, "owner_audit_client").audit_event,
                        installation_id=audit_installation,
                        operation=action,
                        decision="failed",
                        actor_installation_id=audit_installation,
                    )
                except Exception:
                    self._log.debug("owner audit failure write failed", exc_info=True)
            self._log.exception("WebUI mutation failed")
            return _http_error(500, "mutation_failed")
        if isinstance(response, Response):
            if (
                getattr(self, "owner_audit_client", None) is not None
                and audit_installation
            ):
                try:
                    await asyncio.to_thread(
                        getattr(self, "owner_audit_client").audit_event,
                        installation_id=audit_installation,
                        operation=action,
                        decision="applied" if 200 <= response.status_code < 300 else "denied",
                        actor_installation_id=audit_installation,
                    )
                except Exception:
                    self._log.debug("owner audit write failed", exc_info=True)
            return response
        if (
            getattr(self, "owner_audit_client", None) is not None
            and audit_installation
        ):
            try:
                await asyncio.to_thread(
                    getattr(self, "owner_audit_client").audit_event,
                    installation_id=audit_installation,
                    operation=action,
                    decision="denied",
                    actor_installation_id=audit_installation,
                )
            except Exception:
                self._log.debug("owner audit denial write failed", exc_info=True)
        return _http_error(404, "WebUI mutation action not found")

    def _is_webui_mutation_path(self, path: str) -> bool:
        if self.settings_routes.is_mutation_path(path):
            return True
        if re.match(r"^/api/sessions/[^/]+/delete$", path):
            return True
        if re.match(r"^/api/webui/automations/(enable|disable|delete|run|update)$", path):
            return True
        if path in {"/api/board/change", "/api/questions/reply", "/api/mcp-changes/reply"}:
            return True
        if path in _PROJECTS_MUTATION_PATHS or path == _SUPERAGENT_MODEL_ROUTING_PATH:
            return True
        if path in {"/api/webui/recovery/continue", "/api/webui/recovery/dismiss"}:
            return True
        return path in {
            "/api/desktop/notify",
            "/api/mobile/push",
            "/api/file-preview/open",
            "/api/webui/skills/install",
            "/api/webui/skills/update",
            "/api/webui/skills/delete",
            "/api/webui/home/clear",
            "/api/webui/home/claim",
            "/api/webui/sidebar-state/update",
            "/api/workspaces/pick-folder",
            "/api/workspaces/grants/upsert",
            "/api/workspaces/grants/revoke",
            "/api/workspaces/access/add-folder",
            "/api/workspaces/access/resolve",
            "/api/workspaces/access/continue",
            "/api/workspaces/access/cancel",
            "/api/workspaces/access/allow-once",
            "/api/workspaces/access/mode",
            "/api/workspaces/access/prepare-full",
            "/api/workspaces/folders/edit",
            "/api/workspace-directories/resolve",
            "/api/repositories/remember",
            "/api/repositories/forget",
            "/api/repositories/discover",
        }

    @staticmethod
    def _webui_mutation_path(
        action: str,
        payload: dict[str, Any],
    ) -> str | Response:
        path = WEBSOCKET_MUTATION_ROUTES.get(action)
        if path is not None:
            return path
        if action == "session.delete":
            key = payload.get("key")
            if not isinstance(key, str) or not key.strip():
                return _http_error(400, "missing session key")
            return f"/api/sessions/{quote(key, safe='')}/delete"
        connect_action = _WEBUI_CHANNEL_CONNECT_ACTIONS.get(action)
        if connect_action is not None:
            channel = payload.get("channel")
            if not isinstance(channel, str) or re.fullmatch(
                r"[A-Za-z0-9_-]{1,64}",
                channel,
            ) is None:
                return _http_error(400, "invalid channel name")
            return f"/api/settings/channels/{channel}/connect/{connect_action}"
        return _http_error(404, "unknown WebUI mutation action")

    def _mcp_changes_request(self, connection: Any, request: WsRequest, got: str) -> Response:
        def error(status: int, message: str) -> Response:
            return _http_json_response(
                {"error": message}, status=status, extra_headers=_NO_STORE_HEADERS,
            )

        if not self.check_api_token(request):
            return error(401, "Unauthorized")
        if (attached_mobile_identity(connection) is not None and not _typed_owner_identity(connection)) or (
            connection is None and not getattr(request, "_nanobot_owner_installation", None)
        ):
            return error(403, "owner_required")
        if got == "/api/mcp-changes":
            items = self.mcp_cards.pending() if self.mcp_cards else []
            return _http_json_response({"items": items}, extra_headers=_NO_STORE_HEADERS)
        payload = _mutation_payload(request)
        if payload is None or not getattr(request, _WEBUI_MUTATION_REQUEST_ATTR, False):
            return error(405, "WebSocket required")
        try:
            if self.mcp_cards is None or not self.mcp_cards.reply(payload):
                return error(409, "card_stale")
        except ValueError:
            return error(400, "invalid_values")
        return _http_json_response({"answered": True}, extra_headers=_NO_STORE_HEADERS)

    async def _dispatch_resolved(
        self,
        connection: Any,
        request: WsRequest,
        got: str,
    ) -> Any | None:
        if got == "/api/mobile/push":
            from kohaku.remote.edge import AccessIdentity

            identity = attached_mobile_identity(connection)
            payload = _mutation_payload(request)
            if not isinstance(identity, AccessIdentity) or not identity.is_owner or payload is None:
                return _http_error(403, "scope_denied")
            if self.android_push is None:
                return _http_json_response({"enabled": False}, extra_headers=_NO_STORE_HEADERS)
            try:
                result = await asyncio.to_thread(
                    self.android_push.configure, identity.installation_id, payload
                )
            except ValueError:
                return _http_error(400, "Invalid notification registration.")
            except Exception:
                return _http_error(503, "Notification registration is unavailable.")
            self.android_push.wake.set()
            return _http_json_response(result, extra_headers=_NO_STORE_HEADERS)

        # Token issue endpoint
        if self.config.token_issue_path:
            issue_expected = _normalize_config_path(self.config.token_issue_path)
            if got == issue_expected:
                return self._handle_token_issue(connection, request)

        # Bootstrap
        if got == "/webui/bootstrap":
            return self._handle_bootstrap(connection, request)
        if got == "/webui/terminal":
            return self._handle_bootstrap(connection, request, terminal_probe=True)

        # SuperAgent model routing settings update
        if got == _SUPERAGENT_MODEL_ROUTING_PATH:
            return await self._handle_superagent_model_routing_update(connection, request)

        # Settings routes (delegated)
        response = await self.settings_routes.dispatch(connection, request, got)
        if response is not None:
            if got == "/api/settings" and response.status_code == 200:
                return _http_json_response(
                    json.loads(response.body),
                    accept_encoding=_combined_list_header(request.headers, "Accept-Encoding"),
                )
            return response

        # Recovery routes
        response = await self._dispatch_recovery_route(request, got)
        if response is not None:
            return response

        if got == "/api/file-preview/open":
            return await asyncio.to_thread(
                self._handle_file_preview_open, connection, request,
            )

        if got == "/api/generated-assets":
            return await self._handle_all_generated_assets(request)

        # Session routes
        response = await self._dispatch_session_routes(connection, request, got)
        if response is not None:
            return response

        # Media routes
        response = await self._dispatch_media_routes(request, got)
        if response is not None:
            return response

        # Automation routes
        response = await self._dispatch_automation_routes(request, got)
        if response is not None:
            return response

        # Directory browser routes
        response = await self._dispatch_directory_routes(request, got)
        if response is not None:
            return response

        if got in ("/api/mcp-changes", "/api/mcp-changes/reply"):
            return self._mcp_changes_request(connection, request, got)

        if got in ("/api/questions", "/api/questions/reply"):
            if not self.check_api_token(request):
                return _http_error(401, "Unauthorized")
            if (attached_mobile_identity(connection) is not None and not _typed_owner_identity(connection)) or (
                connection is None and not getattr(request, "_nanobot_owner_installation", None)
            ):
                return _http_error(403, "owner_required")
            if got == "/api/questions":
                items = self.questions.pending() if self.questions else []
                return _http_json_response({"items": items}, extra_headers=_NO_STORE_HEADERS)
            payload = _mutation_payload(request)
            if payload is None or not getattr(request, _WEBUI_MUTATION_REQUEST_ATTR, False):
                return _http_error(405, "WebSocket required")
            try:
                if self.questions is None or not self.questions.reply(payload):
                    return _http_error(409, "question_stale")
            except ValueError:
                return _http_error(400, "invalid_answer")
            return _http_json_response({"answered": True}, extra_headers=_NO_STORE_HEADERS)

        if got in ("/api/board", "/api/board/change"):
            return await self._board_request(connection, request, got)

        # Projects read & owner-mutation routes
        response = await self._dispatch_projects_routes(connection, request, got)
        if response is not None:
            return response

        # Misc routes
        response = await self._dispatch_misc_routes(connection, request, got)
        if response is not None:
            return response

        # API 404 (never serve SPA for /api/ routes)
        if got.startswith("/api/"):
            return _http_error(404, "API route not found")

        # Static SPA serving
        if self.static_dist_path is not None:
            response = await asyncio.to_thread(
                self._serve_static,
                got,
                accept_encoding=_combined_list_header(request.headers, "Accept-Encoding"),
            )
            if response is not None:
                return response

        return connection.respond(404, "Not Found")

    def _log_permission_stage(
        self,
        path: str,
        started: float,
        payload: Mapping[str, Any],
        result: Mapping[str, Any],
    ) -> None:
        """Report access-mode mutation cost so a slow switch is attributable."""
        action = "prepare_full" if path.endswith("/prepare-full") else "mode_set"
        mode = payload.get("mode")
        conflict = "error" in result
        report = getattr(self._log, "info", None)
        if report is None:
            return
        report(
            "webui permission action={} mode={} conflict={} duration_ms={}",
            action,
            mode if isinstance(mode, str) else "none",
            conflict,
            int((time.perf_counter() - started) * 1000),
        )

    def _log_slow_http(self, path: str, response: Any | None, started: float) -> None:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        if elapsed_ms < _SLOW_WEBUI_HTTP_LOG_MS:
            return
        if not (path.startswith("/api/") or path == "/webui/bootstrap"):
            return
        status = getattr(response, "status_code", None)
        self._log.warning(
            "slow webui http route path={} status={} duration_ms={}",
            path,
            status if status is not None else "none",
            elapsed_ms,
        )

    # -- Token issue --------------------------------------------------------

    def _handle_token_issue(self, connection: Any, request: Any) -> Any:
        secret = self.config.token_issue_secret.strip() or self.config.token.strip()
        if not secret:
            self._log.error(
                "token_issue_path is set but token_issue_secret and token are empty; "
                "refusing to issue connection tokens without a secret"
            )
            return _http_json_response(
                {"error": "token issuance requires a configured secret"},
                status=403,
                extra_headers=_NO_STORE_HEADERS,
            )
        if not _issue_route_secret_matches(request.headers, secret):
            return connection.respond(401, "Unauthorized")
        if not self.tokens.can_issue():
            self._log.error(
                "too many outstanding issued tokens ({}), rejecting issuance",
                len(self.tokens.issued_tokens),
            )
            return _http_json_response(
                {"error": "too many outstanding tokens"},
                status=429,
                extra_headers=_NO_STORE_HEADERS,
            )
        token_value = self.tokens.issue_token(self.config.token_ttl_s)
        return _http_json_response(
            token_response_payload(token_value, self.config.token_ttl_s),
            extra_headers=_NO_STORE_HEADERS,
        )

    # -- Bootstrap ----------------------------------------------------------

    def _handle_bootstrap(
        self, connection: Any, request: Any, *, terminal_probe: bool = False,
    ) -> Response:
        secret = self.config.token_issue_secret.strip() or self.config.token.strip()
        is_local_browser = _is_local_browser_request(connection, request.headers)
        is_proxy_authenticated = _is_trusted_proxy_authenticated_request(
            connection,
            request.headers,
            self.config,
        )
        if not is_proxy_authenticated:
            if secret:
                if not _issue_route_secret_matches(request.headers, secret):
                    return _http_error(401, "Unauthorized")
            elif not is_local_browser:
                return _http_error(403, "bootstrap is localhost-only")

        terminal = {"protocolVersion": 1, "gatewayId": self.tokens.instance_id}
        if terminal_probe:
            # Capability probing does not allocate credentials or acquire client leases.
            return _http_json_response(terminal, extra_headers=_NO_STORE_HEADERS)

        if is_proxy_authenticated:
            payload = {
                "ws_path": _normalize_config_path(self.config.path),
                "ws_url": self._bootstrap_ws_url(request),
                "limits": self.ingress.bootstrap_limits(
                    max_frame_bytes=self.config.max_message_bytes,
                ),
                "model_name": _resolve_bootstrap_model_name(
                    self.runtime_model_name,
                    self.settings.config.path,
                ),
                "runtime_surface": self._runtime_surface,
                "runtime_capabilities": self._capabilities,
                "request_settings_version": 1,
            }
            return _http_json_response(payload, extra_headers=_NO_STORE_HEADERS)

        api_token_allowed = bool(secret) or is_local_browser
        if not self.tokens.can_issue(include_api_token=api_token_allowed):
            return _http_response(
                json.dumps({"error": "too many outstanding tokens"}).encode("utf-8"),
                status=429,
                content_type="application/json; charset=utf-8",
                extra_headers=_NO_STORE_HEADERS,
            )
        token = self.tokens.issue_token(self.config.token_ttl_s, audience="webui")
        api_token = (
            self.tokens.issue_api_token(self.config.token_ttl_s)
            if api_token_allowed
            else None
        )

        ws_url = self._bootstrap_ws_url(request)
        expected_path = _normalize_config_path(self.config.path)
        payload = {
            "token": token,
            "terminal": terminal,
            "ws_path": expected_path,
            "ws_url": ws_url,
            "expires_in": self.config.token_ttl_s,
            "limits": self.ingress.bootstrap_limits(
                max_frame_bytes=self.config.max_message_bytes,
            ),
            "model_name": _resolve_bootstrap_model_name(
                self.runtime_model_name,
                self.settings.config.path,
            ),
            "runtime_surface": self._runtime_surface,
            "runtime_capabilities": self._capabilities,
            "request_settings_version": 1,
        }
        if api_token is not None:
            payload["api_token"] = api_token
        return _http_json_response(payload, extra_headers=_NO_STORE_HEADERS)

    def _bootstrap_ws_url(self, request: Any) -> str:
        headers = getattr(request, "headers", {}) or {}
        if self.config.public_ws_url:
            return self.config.public_ws_url
        host = _safe_host_header(_case_insensitive_header(headers, "Host"))
        if not host:
            host = _host_for_url(self.config.host, self.config.port)
        proto = _case_insensitive_header(headers, "X-Forwarded-Proto")
        proto = proto.split(",", 1)[0].strip().lower()
        secure = proto in {"https", "wss"} or bool(self.config.ssl_certfile.strip())
        scheme = "wss" if secure else "ws"
        expected_path = _normalize_config_path(self.config.path)
        return f"{scheme}://{host}{expected_path}"

    def _mcp_oauth_redirect_uri(self, request: WsRequest) -> str:
        """Derive the browser callback from the same public origin as WebSocket bootstrap."""
        from kohaku.agent.tools.mcp_oauth import MCP_OAUTH_CALLBACK_PATH

        public_ws_url = urlsplit(self._bootstrap_ws_url(request))
        scheme = "https" if public_ws_url.scheme == "wss" else "http"
        return urlunsplit((scheme, public_ws_url.netloc, MCP_OAUTH_CALLBACK_PATH, "", ""))

    # -- Session routes -----------------------------------------------------

    async def _dispatch_session_routes(
        self,
        connection: Any,
        request: WsRequest,
        got: str,
    ) -> Response | None:
        route = re.match(r"^/api/sessions/([^/]+)/", got)
        if route:
            key = _decode_api_key(route.group(1))
            if key and is_archived(key):
                if (getattr(request, "_projects_mobile_read_owner", True) is False
                        or attached_mobile_identity(connection) is not None and not _typed_owner_identity(connection)
                        or not self.check_api_token(request) or self.session_manager is None
                        or not archive_matches(self.session_manager, key)):
                    return _http_error(404, "session not found")
        m = re.match(r"^/api/sessions/([^/]+)/processes$", got)
        if m:
            return await self._handle_session_processes(request, m.group(1))

        m = re.match(r"^/api/sessions/([^/]+)/processes/([^/]+)/output$", got)
        if m:
            return await self._handle_session_processes(request, m.group(1), m.group(2))

        m = re.match(r"^/api/sessions/([^/]+)/delegated-children$", got)
        if m:
            # The Stop target reads live event-loop task state, so resolve it
            # here. Only the child scan moves to the worker thread.
            return await asyncio.to_thread(
                self._build_delegated_children_response,
                request,
                m.group(1),
                self._live_stop_target(m.group(1)),
            )

        m = re.match(r"^/api/sessions/([^/]+)/webui-thread$", got)
        if m:
            return await self._handle_webui_thread_get_async(
                request, m.group(1), connection=connection,
            )

        m = re.match(r"^/api/sessions/([^/]+)/context$", got)
        if m:
            return await self._handle_session_context_get(request, m.group(1))

        m = re.match(r"^/api/sessions/([^/]+)/turns$", got)
        if m:
            return await self._handle_session_turns_get(request, m.group(1))

        m = re.match(r"^/api/sessions/([^/]+)/file-preview$", got)
        if m:
            return await asyncio.to_thread(
                self._handle_file_preview, connection, request, m.group(1),
            )

        m = re.match(r"^/api/sessions/([^/]+)/workspace-changes$", got)
        if m:
            return await self._handle_workspace_changes(request, m.group(1))

        m = re.match(r"^/api/sessions/([^/]+)/workspace-changes/diff$", got)
        if m:
            return await self._handle_workspace_changes(request, m.group(1), diff=True)

        m = re.match(r"^/api/sessions/([^/]+)/generated-assets$", got)
        if m:
            return await self._handle_generated_assets(request, m.group(1))

        m = re.match(r"^/api/sessions/([^/]+)/artifacts$", got)
        if m:
            return await self._handle_session_artifacts(request, m.group(1))

        m = re.match(r"^/api/sessions/([^/]+)/automations$", got)
        if m:
            return await self._handle_session_automations_async(request, m.group(1))

        m = re.match(r"^/api/sessions/([^/]+)/delete$", got)
        if m:
            response = await asyncio.to_thread(
                self._handle_session_delete, request, m.group(1),
            )
            if response.status_code == 200 and self.projects_invalidator is not None:
                decoded = _decode_api_key(m.group(1))
                if decoded is not None:
                    self.projects_invalidator.notify_work_changed(session_key=decoded)
            return response

        return None

    async def _handle_workspace_changes(
        self, request: WsRequest, key: str, *, diff: bool = False,
    ) -> Response:
        """Read-only git changes of the session's workspace (list, or one file's diff)."""
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        decoded_key = _decode_api_key(key)
        if decoded_key is None or not _is_websocket_channel_session_key(decoded_key):
            return _http_error(404, "session not found")
        query = _parse_query(request.path)
        allowed = {"scope", "base", "path"} if diff else {"scope", "base"}
        if set(query) - allowed or any(len(values) != 1 for values in query.values()):
            return _http_error(400, "unsupported workspace changes query")
        try:
            project_path = self.workspaces.scope_for_session_key(decoded_key).project_path
        except Exception:
            self._log.exception("workspace changes scope projection failed")
            return _http_error(503, "permission_state_unavailable")
        try:
            change_scope = parse_workspace_changes_scope(_query_first(query, "scope"))
            base = _query_first(query, "base") or None
            if not diff:
                payload = await workspace_changes(project_path, scope=change_scope, base=base)
            else:
                file_path = _query_first(query, "path")
                if not file_path:
                    return _http_error(400, "path is required")
                payload = await workspace_change_diff(
                    project_path, scope=change_scope, base=base, path=file_path,
                )
        except WorkspaceChangesError as exc:
            return _http_error(exc.status, exc.message)
        return _http_json_response(payload, extra_headers=_NO_STORE_HEADERS)

    async def _handle_session_processes(
        self, request: WsRequest, key: str, process_id: str | None = None,
    ) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        decoded_key = _decode_api_key(key)
        if decoded_key is None or not is_valid_webui_chat_id(webui_chat_id(decoded_key)):
            return _http_error(404, "session not found")
        if process_id is None:
            list_processes = self.list_session_processes
            snapshots = await list_processes(decoded_key) if list_processes is not None else []
            return _http_json_response(
                {"processes": [process_payload(snapshot) for snapshot in snapshots]},
                extra_headers=_NO_STORE_HEADERS,
            )
        read_output = self.read_session_process_output
        if not is_process_id(process_id) or read_output is None:
            return _http_error(404, "process not found")
        raw_max = _parse_query(request.path).get("max_chars")
        max_chars = DEFAULT_PROCESS_OUTPUT_CHARS
        if raw_max is not None:
            if len(raw_max) != 1 or re.fullmatch(r"[0-9]{1,5}", raw_max[0]) is None:
                return _http_error(400, "invalid max_chars")
            max_chars = int(raw_max[0])
            if not 1 <= max_chars <= MAX_OUTPUT_CHARS:
                return _http_error(400, "invalid max_chars")
        result = await read_output(decoded_key, process_id, max_chars)
        if result is None:
            return _http_error(404, "process not found")
        return _http_json_response({
            "process_id": result.process_id,
            "output": result.output,
            "truncated": result.truncated,
            "state": result.state,
        }, extra_headers=_NO_STORE_HEADERS)

    async def _dispatch_recovery_route(
        self,
        request: WsRequest,
        path: str,
    ) -> Response | None:
        match = re.fullmatch(r"/api/webui/recovery/(continue|dismiss)", path)
        if match is None:
            return None
        if not getattr(request, _WEBUI_MUTATION_REQUEST_ATTR, False):
            return _http_error(405, "WebUI recovery actions require an authenticated WebSocket")
        if self.recovery_action is None:
            return _http_error(503, "WebUI recovery is unavailable")
        payload = _mutation_payload(request)
        if payload is None:
            return _http_error(400, "invalid recovery payload")
        try:
            result = await self.recovery_action(match.group(1), payload)
        except RecoveryActionError as exc:
            return _http_error(exc.status, str(exc))
        return _http_json_response(result)

    async def _handle_session_context_get(self, request: WsRequest, key: str) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        decoded_key = _decode_api_key(key)
        if decoded_key is None:
            return _http_error(400, "invalid session key")
        if not _is_websocket_channel_session_key(decoded_key):
            return _http_error(404, "session not found")
        if self.session_manager is None:
            return _http_error(503, "session manager unavailable")
        session = await asyncio.to_thread(
            self.session_manager.read_session_snapshot,
            decoded_key,
        )
        if session is None:
            return _http_error(404, "session not found")
        return _http_json_response(session_context_payload(session))

    async def _handle_session_turns_get(self, request: WsRequest, key: str) -> Response:
        """Summarise a page of saved turns for the prompt navigator."""
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        decoded_key = _decode_api_key(key)
        if decoded_key is None:
            return _http_error(400, "invalid session key")
        if not _is_websocket_channel_session_key(decoded_key):
            return _http_error(404, "session not found")
        query = _parse_query(request.path)
        if set(query) - {"limit", "before"} or any(
            len(values) != 1 for values in query.values()
        ):
            return _http_error(400, "invalid turn index query")
        limit_value = _query_first(query, "limit")
        limit: int | None = None
        if limit_value is not None:
            try:
                limit = int(limit_value)
            except ValueError:
                return _http_error(400, "invalid limit")
            if limit <= 0:
                return _http_error(400, "invalid limit")
        before = _query_first(query, "before")
        return await asyncio.to_thread(
            self._session_turns_response, decoded_key, limit=limit, before=before,
        )

    def _session_turns_response(
        self, key: str, *, limit: int | None, before: str | None,
    ) -> Response:
        from kohaku.webui.transcript import session_turn_index

        sessions = self.session_manager
        if sessions is None:
            return _http_error(503, "session manager unavailable")
        try:
            # The projection runs off-thread. Read the source and labels under
            # the same files lock so deletion cannot race the two steps.
            with sessions.locked_session_files():
                source = self._read_saved_history_source(key)
                if isinstance(source, Response):
                    return source
                source_state = (
                    source.state
                    if isinstance(source, (SavedSourceMetadata, SourceSnapshot))
                    else None
                )
                payload = session_turn_index(
                    key, limit=limit, before=before, expected_source=source_state,
                )
                if payload is not None and source_state is not None:
                    payload["source"] = _source_origin_payload(source_state)
        except HistoryWindowError as exc:
            return _http_error(exc.status_code, exc.detail)
        except Exception:
            self._log.exception("session turn index read failed")
            return _http_error(503, "session_read_unavailable")
        if payload is None:
            return _http_error(404, "session not found")
        return _http_json_response(payload)

    async def _handle_sessions_list(self, request: WsRequest) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        if self.session_manager is None:
            return _http_error(503, "session manager unavailable")
        payload = await asyncio.to_thread(self._sessions_list_payload)
        return _http_json_response(
            payload,
            accept_encoding=_combined_list_header(request.headers, "Accept-Encoding"),
        )

    def _sessions_list_payload(self) -> dict[str, Any]:
        assert self.session_manager is not None
        from kohaku.session.webui_turns import websocket_turn_wall_started_at

        home_key = project_home({}).get("home_session_key")
        hidden = archived_keys()
        sessions = [s for s in list_webui_sessions(self.session_manager) if s.get("key") not in hidden]
        # Resume the same claimed key if the client disconnected before its first send.
        if home_key and home_key not in hidden and not any(s.get("key") == home_key for s in sessions):
            sessions.append({"key": home_key, "title": "Kohaku", "preview": "", HAS_HISTORY_FIELD: False})
        cleaned: list[dict[str, Any]] = []
        default_scope: WorkspaceScope | None = None
        for s in sessions:
            key = s.get("key")
            if not (isinstance(key, str) and is_webui_session_key(key)):
                continue
            chat_id = key.split(":", 1)[1]
            started_at = websocket_turn_wall_started_at(chat_id)
            # A chat appears once it has history, or while its first turn runs.
            if key != home_key and s.get(HAS_HISTORY_FIELD) is False and started_at is None:
                continue
            row = {
                k: v
                for k, v in s.items()
                if k != "path" and k not in WEBUI_SESSION_INDEX_INTERNAL_FIELDS
            }
            # Keep the additive recovery field absent for ordinary sessions so
            # older clients and compact list responses stay unchanged.
            if row.get("recovery_state") is None:
                row.pop("recovery_state", None)
            if started_at is not None:
                row["run_started_at"] = started_at
            if default_scope is None:
                default_scope = self.workspaces.default_scope()
            scope_present, raw_scope = indexed_workspace_scope(s)
            scope = self.workspaces.scope_for_indexed_metadata(
                raw_scope,
                scope_present=scope_present,
                default_scope=default_scope,
            )
            if key == home_key and not scope_present and not s.get(HAS_HISTORY_FIELD):
                scope = self.workspaces.restricted_default_scope()
            row["workspace_scope"] = self.workspaces.scope_payload(scope)
            cleaned.append(row)
        return {"sessions": cleaned, "harness_capabilities": harness_capabilities()}

    def _live_stop_target(self, key: str) -> dict[str, object] | None:
        """Resolve the live Stop target on the event loop that owns the run."""
        decoded_key = _decode_api_key(key)
        if decoded_key is None or self.stop_target_for_key is None:
            return None
        return self.stop_target_for_key(decoded_key)

    def _build_delegated_children_response(
        self,
        request: WsRequest,
        key: str,
        stop_target: dict[str, object] | None,
    ) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        decoded_key = _decode_api_key(key)
        if decoded_key is None or not _is_websocket_channel_session_key(decoded_key):
            return _http_error(404, "session not found")
        if self.session_manager is None:
            return _http_error(503, "session manager unavailable")
        parent = self.session_manager.read_session_snapshot(decoded_key)
        if parent is None:
            return _http_error(404, "session not found")
        try:
            self.workspaces.scope_for_session_key(decoded_key)
        except Exception:
            self._log.exception("delegated child hydration scope projection failed")
            return _http_error(503, "permission_state_unavailable")
        query = _parse_query(request.path)
        if set(query) - {"limit", "before"} or any(
            len(values) != 1 for values in query.values()
        ):
            return _http_error(400, "unsupported delegated children query")
        raw_limit = _query_first(query, "limit")
        try:
            limit = _child_page_limit(raw_limit, default=50)
        except ValueError:
            return _http_error(400, "invalid limit")
        before = _query_first(query, "before")

        try:
            sessions = self.session_manager.list_sessions()
        except Exception:
            self._log.exception("delegated child hydration scan failed")
            return _http_error(503, "session list unavailable")
        root_source = _current_source_snapshot(self.session_manager, decoded_key)
        root_binding = _session_lifetime_digest(
            decoded_key,
            parent.incarnation,
            parent.generation,
            root_source.state.store_identity if root_source is not None else "",
        )
        from kohaku.session.runtime_authority import read_runtime_session

        session_snapshots: dict[str, Any] = {decoded_key: parent}
        source_snapshots: dict[str, SourceSnapshot | None] = {decoded_key: root_source}
        children: list[dict[str, Any]] = []
        for info in sessions:
            child_key = info.get("key")
            if not isinstance(child_key, str) or not child_key.startswith("delegated:"):
                continue
            metadata = self.session_manager.read_session_metadata(child_key)
            metadata_value = metadata.get("metadata") if isinstance(metadata, dict) else None
            if not isinstance(metadata_value, dict):
                continue
            payload_value = cast(dict[str, Any], metadata_value).get("delegation_child")
            if not isinstance(payload_value, dict):
                continue
            payload = cast(dict[str, Any], payload_value)
            payload_root = payload.get("root_key")
            if isinstance(payload_root, str) and payload_root and payload_root != decoded_key:
                continue
            payload_parent = payload.get("parent_key")
            if (
                isinstance(payload_parent, str)
                and payload_parent
                and not payload_parent.startswith("delegated:")
                and payload_parent != decoded_key
            ):
                continue
            try:
                ancestry = _load_child_ancestry(
                    self.session_manager,
                    child_key,
                    payload,
                    source_snapshots=source_snapshots,
                    session_snapshots=session_snapshots,
                )
            except (ValueError, OSError):
                continue
            if ancestry.root_key != decoded_key:
                continue
            runtime = read_runtime_session(
                self.session_manager,
                child_key,
                session_snapshots=session_snapshots,
            )
            child = _hydrated_child_payload(
                child_key,
                payload,
                parent_key=ancestry.parent_key,
                root_key=ancestry.root_key,
                parent_source=ancestry.parent_state,
                root_source=ancestry.root_state,
                child_source=ancestry.child_state,
                runtime_executable=(runtime.present and runtime.executable),
            )
            if child is not None:
                children.append(child)
        children.sort(
            key=lambda item: (
                _updated_at_sort_value(item.get("created_at")),
                str(item.get("child_session_key") or ""),
            ),
            reverse=True,
        )

        start = 0
        if before:
            cursor = _decode_child_cursor(before, kind="delegated_children")
            if cursor is None or cursor.get("root") != root_binding:
                return _http_error(409, "delegated_children_cursor_stale")
            anchor = cursor.get("anchor")
            anchor_index = next(
                (
                    index
                    for index, child in enumerate(children)
                    if child.get("child_session_key") == anchor
                ),
                None,
            )
            if anchor_index is None:
                return _http_error(409, "delegated_children_cursor_stale")
            start = anchor_index + 1
        page_children = children[start:start + limit]
        has_more = start + len(page_children) < len(children)
        next_cursor = (
            _encode_child_cursor(
                "delegated_children",
                anchor=str(page_children[-1]["child_session_key"]),
                root=root_binding,
            )
            if has_more and page_children else None
        )
        return _http_json_response({
            "schemaVersion": WEBUI_TRANSCRIPT_SCHEMA_VERSION,
            "parentSessionKey": decoded_key,
            "stop_target": stop_target,
            "children": page_children,
            "page": {
                "before_cursor": next_cursor,
                "has_more_before": has_more,
                "loaded_message_count": len(page_children),
            },
        })

    async def _handle_webui_thread_get_async(
        self,
        request: WsRequest,
        key: str,
        *,
        connection: Any | None = None,
    ) -> Response:
        """Project the desktop thread off the event loop and resolve Stop on the loop."""
        read_stop_target = self.stop_target_for_key
        read_run_state = self.run_state_for_key
        if read_stop_target is None and read_run_state is None:
            return await asyncio.to_thread(
                self._handle_webui_thread_get,
                request,
                key,
                connection=connection,
            )
        snapshot: SourceSnapshot | None = None
        run_state_key: str | None = None

        def defer_stop_target(
            _key: str, *, source_snapshot: SourceSnapshot | None = None,
        ) -> None:
            nonlocal snapshot
            snapshot = source_snapshot

        def defer_run_state(session_key: str) -> None:
            nonlocal run_state_key
            run_state_key = session_key

        result = await asyncio.to_thread(
            self._build_webui_thread_payload,
            request,
            key,
            connection=connection,
            stop_target_reader=defer_stop_target if read_stop_target is not None else None,
            run_state_reader=defer_run_state if read_run_state is not None else None,
        )
        if isinstance(result, Response):
            return result
        if snapshot is not None and read_stop_target is not None:
            result["stop_target"] = read_stop_target(
                snapshot.state.session_key,
                source_snapshot=snapshot,
            )
        if run_state_key is not None and read_run_state is not None:
            result["run_state"] = read_run_state(run_state_key)
        if (
            run_state_key is not None
            and self.live_approvals_for_key is not None
            and (attached_mobile_identity(connection) is None or _typed_owner_identity(connection))
        ):
            result["pending_approvals"] = self.live_approvals_for_key(run_state_key)
        accept_encoding = _combined_list_header(request.headers, "Accept-Encoding")
        return await asyncio.to_thread(
            _http_json_response,
            result,
            accept_encoding=accept_encoding,
        )

    def _handle_webui_thread_get(
        self,
        request: WsRequest,
        key: str,
        *,
        connection: Any | None = None,
        allow_remote_permissions: bool = False,
        remote_owner: bool = False,
        stop_target_reader: StopTargetReader | None = None,
        run_state_reader: Callable[[str], RunState | None] | None = None,
    ) -> Response:
        result = self._build_webui_thread_payload(
            request,
            key,
            connection=connection,
            allow_remote_permissions=allow_remote_permissions,
            remote_owner=remote_owner,
            stop_target_reader=stop_target_reader,
            run_state_reader=run_state_reader,
        )
        if isinstance(result, Response):
            return result
        return _http_json_response(
            result,
            accept_encoding=_combined_list_header(request.headers, "Accept-Encoding"),
        )

    def _build_webui_thread_payload(
        self,
        request: WsRequest,
        key: str,
        *,
        connection: Any | None = None,
        allow_remote_permissions: bool = False,
        remote_owner: bool = False,
        stop_target_reader: StopTargetReader | None = None,
        run_state_reader: Callable[[str], RunState | None] | None = None,
    ) -> dict[str, Any] | Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        decoded_key = _decode_api_key(key)
        if decoded_key is None:
            return _http_error(400, "invalid session key")
        query = _parse_query(request.path)
        view = _query_first(query, "view")
        if "view" in query and (len(query["view"]) != 1 or view not in {"history", "controls"}):
            return _http_error(400, "invalid thread view")
        is_child = decoded_key.startswith("delegated:")
        if not (_is_websocket_channel_session_key(decoded_key) or is_child):
            return _http_error(404, "session not found")
        if view == "controls" and (is_child or set(query) != {"view"}):
            return _http_error(400, "invalid thread controls query")
        child_limit = 160
        before: str | None = None
        child_payload: dict[str, Any] | None = None
        child_ancestry: _ChildAncestry | None = None
        if is_child:
            if set(query) - {"limit", "direction", "before", "view"}:
                return _http_error(400, "unsupported child history query")
            if any(len(values) != 1 for values in query.values()):
                return _http_error(400, "invalid child history query")
            try:
                child_limit = _child_page_limit(
                    _query_first(query, "limit"),
                    default=160,
                )
            except ValueError:
                return _http_error(400, "invalid limit")
            direction = _query_first(query, "direction")
            if direction is not None and direction != "latest":
                return _http_error(400, "invalid direction")
            before = _query_first(query, "before")
            child_metadata = (
                self.session_manager.read_session_metadata(decoded_key)
                if self.session_manager is not None else None
            )
            metadata_value = (
                child_metadata.get("metadata")
                if isinstance(child_metadata, dict) else None
            )
            metadata = (
                cast(dict[str, Any], metadata_value)
                if isinstance(metadata_value, dict) else None
            )
            payload_value = (
                metadata.get("delegation_child") if metadata is not None else None
            )
            child_payload = (
                cast(dict[str, Any], payload_value)
                if isinstance(payload_value, dict) else None
            )
            if child_payload is None:
                return _http_error(404, "session not found")
            parent_key = child_payload.get("parent_key")
            if (
                not isinstance(parent_key, str)
                or not parent_key
                or self.session_manager is None
            ):
                return _http_error(404, "session not found")
            try:
                child_ancestry = _load_child_ancestry(
                    self.session_manager,
                    decoded_key,
                    child_payload,
                )
            except (ValueError, OSError):
                return _http_error(404, "session not found")
            from kohaku.session.runtime_authority import read_runtime_session

            runtime_state = read_runtime_session(self.session_manager, decoded_key)
            # Keep malformed historical child data readable. A stale parent
            # reference is different: the new parent must not acquire the old
            # child's live route.
            if (
                runtime_state.present
                and not runtime_state.executable
                and runtime_state.issue == "stale_parent"
            ):
                return _http_error(404, "session not found")
            scope_key = child_ancestry.root_key
        else:
            scope_key = decoded_key
        snapshot: SourceSnapshot | None = None
        saved_source: SavedSourceMetadata | None = None
        source_state: SourceState | None = None
        if not is_child:
            if view == "history":
                saved_or_snap = self._read_saved_history_source(decoded_key)
                if isinstance(saved_or_snap, Response):
                    return saved_or_snap
                if isinstance(saved_or_snap, SavedSourceMetadata):
                    saved_source = saved_or_snap
                    source_state = saved_source.state
                else:
                    snapshot = saved_or_snap
                    source_state = snapshot.state if isinstance(snapshot, SourceSnapshot) else None
            else:
                source = self._read_thread_source(decoded_key, require_saved_read=view is not None)
                if isinstance(source, Response):
                    return source
                snapshot = source
                source_state = snapshot.state if isinstance(snapshot, SourceSnapshot) else None
        try:
            if view == "history":
                # The saved folder resolves relative markdown paths only.
                # Signing still requires the media reader's own authorization.
                scope = self.workspaces.scope_for_session_key(
                    scope_key,
                    source_snapshot=snapshot,
                    saved_source=saved_source,
                    include_live_permissions=False,
                )
            else:
                scope = self.workspaces.scope_for_session_key(scope_key, source_snapshot=snapshot)
        except Exception:
            self._log.exception("workspace thread scope projection failed")
            return _http_error(503, "permission_state_unavailable")
        if view == "controls":
            return self._thread_with_controls_payload(
                request, decoded_key, {"view": "controls", "sessionKey": decoded_key},
                snapshot=snapshot, scope=scope, connection=connection,
                allow_remote_permissions=allow_remote_permissions, remote_owner=remote_owner,
                stop_target_reader=stop_target_reader,
                run_state_reader=run_state_reader,
            )
        allow_folder_grants = self.workspaces.folder_grants_allowed_for_session(scope_key)
        if (
            is_child
            and child_payload is not None
            and child_ancestry is not None
            and self.session_manager is not None
        ):
            return _child_history_response(
                self,
                decoded_key,
                child_payload,
                child_ancestry,
                limit=child_limit,
                before=before,
                scope=scope,
                allow_folder_grants=allow_folder_grants,
                include_workspace_scope=view != "history",
            )

        @cache
        def load_session_messages() -> list[dict[str, Any]] | None:
            if snapshot is not None:
                return snapshot.events
            if self.session_manager is None:
                return None
            if saved_source is not None:
                loaded = self.session_manager.read_existing_canonical_source(decoded_key)
                return loaded[1].events if loaded is not None else None
            session_data = self.session_manager.read_session_file(decoded_key)
            raw_messages = session_data.get("messages") if isinstance(session_data, dict) else None
            if isinstance(raw_messages, list) and raw_messages:
                raw_session_messages = cast(list[Any], raw_messages)
                return [
                    cast(dict[str, Any], raw_message)
                    for raw_message in raw_session_messages
                    if isinstance(raw_message, dict)
                ]
            return None

        raw_limit = _query_first(query, "limit")
        limit: int | None = None
        if raw_limit is not None and raw_limit.strip():
            try:
                limit = int(raw_limit)
            except ValueError:
                return _http_error(400, "invalid limit")
        direction = _query_first(query, "direction")
        if direction is not None and direction not in {"latest", "before", "after", "around"}:
            return _http_error(400, "invalid direction")
        before = _query_first(query, "before")
        after = _query_first(query, "after")
        around = _query_first(query, "around")
        prompt_id = _query_first(query, "prompt_id")
        if sum(1 for val in (before, after, around or prompt_id) if val is not None) > 1:
            return _http_error(400, "conflicting history window cursors")
        from kohaku.session.webui_turns import (
            websocket_turn_id,
            websocket_turn_transcript_persistence_failed,
            websocket_turn_wall_started_at,
        )

        chat_id = decoded_key.split(":", 1)[1]
        active_turn_started_at = None if is_child else websocket_turn_wall_started_at(chat_id)
        active_turn_id = None if is_child else websocket_turn_id(chat_id)
        active_turn_transcript_persistence_failed = (
            False if is_child else websocket_turn_transcript_persistence_failed(chat_id)
        )

        canonical_events_loader: Callable[[Sequence[str]], Mapping[str, Mapping[str, Any]]] | None = None
        sessions = self.session_manager
        if source_state is not None and sessions is not None:
            bound_state = source_state
            bound_sessions = sessions

            def _load_canonical_events(
                event_ids: Sequence[str],
            ) -> dict[str, dict[str, Any]]:
                return bound_sessions.read_canonical_events_by_ids(
                    decoded_key,
                    list(event_ids),
                    expected_source=bound_state,
                )

            canonical_events_loader = _load_canonical_events

        def build_thread(limit_value: int | None) -> dict[str, Any] | None:
            return build_webui_thread_response(
                decoded_key,
                augment_user_media=lambda paths: self.media.augment_transcript_media(
                    paths,
                    allow_folder_grants=allow_folder_grants,
                ),
                augment_assistant_media=lambda paths: self.media.augment_transcript_media(
                    paths,
                    allow_folder_grants=allow_folder_grants,
                ),
                augment_assistant_text=lambda text: self.media.rewrite_local_markdown_images(
                    text,
                    workspace_path=scope.project_path,
                    allow_folder_grants=allow_folder_grants,
                    publication=False,
                ),
                session_messages_loader=load_session_messages,
                active_turn_started_at=active_turn_started_at,
                active_turn_id=active_turn_id,
                active_turn_transcript_persistence_failed=(
                    active_turn_transcript_persistence_failed
                ),
                limit=limit_value,
                direction=direction,
                before=before,
                after=after,
                around=around,
                prompt_id=prompt_id,
                expected_source=source_state,
                canonical_events_loader=canonical_events_loader,
            )

        try:
            data: dict[str, Any] | None = build_thread(limit)
            # Bound one response by showing fewer turns, never by trimming a turn:
            # every client receives identical content for the turns it gets. The
            # ceiling applies to the no-query compatibility path as well, so it is
            # independent of a caller-supplied ``limit``.
            if data is not None:
                effective_limit = limit
                while (
                    len(json.dumps(data, ensure_ascii=False).encode("utf-8"))
                    > THREAD_PROJECTION_BUDGET_BYTES
                ):
                    if effective_limit is None:
                        effective_limit = max(1, len(data["messages"]) // 2)
                    elif effective_limit > 1:
                        effective_limit = max(1, effective_limit // 2)
                    else:
                        break
                    smaller_page = build_thread(effective_limit)
                    if smaller_page is None:
                        break
                    data = smaller_page
        except HistoryWindowError as exc:
            return _http_error(exc.status_code, exc.detail)

        if data is None:
            if saved_source is not None:
                is_webui = saved_source.webui
            elif snapshot is not None:
                is_webui = snapshot.header["metadata"].get("webui") is True
            else:
                metadata_payload = (
                    self.session_manager.read_session_metadata(decoded_key)
                    if self.session_manager is not None else None
                )
                metadata = metadata_payload.get("metadata") if metadata_payload is not None else None
                is_webui = (
                    type(metadata) is dict
                    and cast(dict[str, object], metadata).get("webui") is True
                )
            if not is_webui:
                return _http_error(404, "webui thread not found")
            data = {
                "schemaVersion": WEBUI_TRANSCRIPT_SCHEMA_VERSION,
                "sessionKey": decoded_key,
                "messages": [],
                "completed_turn_ids": [],
                "has_pending_tool_calls": False,
                "active_turn_id": active_turn_id,
            }
            if (
                limit is not None
                or direction is not None
                or before is not None
                or after is not None
                or around is not None
                or prompt_id is not None
            ):
                data["page"] = {
                    "has_more_before": False,
                    "has_more_after": False,
                    "loaded_message_count": 0,
                    "total_known_message_count": 0,
                    "user_message_offset": 0,
                }
        if view == "history":
            data["view"] = "history"
            if source_state is not None:
                data["source"] = _source_origin_payload(source_state)
            read_run_state = run_state_reader or self.run_state_for_key
            if read_run_state is not None:
                data["run_state"] = read_run_state(decoded_key)
            if remote_owner:
                if snapshot is None and source_state is not None and sessions is not None:
                    try:
                        source = sessions.read_existing_canonical_source(
                            decoded_key,
                            header_only=True,
                            expected_binding={
                                "store_identity": source_state.store_identity,
                                "incarnation": source_state.incarnation,
                                "generation": source_state.generation,
                            },
                        )
                    except SessionWriteConflict:
                        return _http_error(409, "source_changed")
                    except (OSError, ValueError):
                        return _http_error(503, "session_read_unavailable")
                    snapshot = source[1] if source is not None else None
                _add_thread_harness_fields(data, snapshot)
            return _http_json_response(
                data,
                accept_encoding=_combined_list_header(request.headers, "Accept-Encoding"),
            )
        return self._thread_with_controls_payload(
            request, decoded_key, data,
            snapshot=snapshot, scope=scope, connection=connection,
            allow_remote_permissions=allow_remote_permissions, remote_owner=remote_owner,
            stop_target_reader=stop_target_reader,
            run_state_reader=run_state_reader,
        )

    def _read_saved_history_source(
        self, key: str,
    ) -> SavedSourceMetadata | SourceSnapshot | Response | None:
        """Prefer bounded browse metadata before falling back to full canonical validation."""
        sessions = self.session_manager
        if sessions is None:
            return None
        if sessions.has_managed_authority:
            try:
                saved = sessions.read_saved_source_metadata(key)
            except Exception:
                self._log.exception("saved source metadata browse failed")
                return _http_error(503, "session_read_unavailable")
            if saved is not None:
                if not saved.webui:
                    return _http_error(404, "session not found")
                return saved
        return self._read_thread_source(key, require_saved_read=True)

    def _read_thread_source(
        self, key: str, *, require_saved_read: bool,
    ) -> SourceSnapshot | Response | None:
        """Apply the same source check before projecting rows or prompt labels."""
        sessions = self.session_manager
        if sessions is None:
            return None
        try:
            source = sessions.read_existing_canonical_source(key)
            if source is not None:
                snapshot = source[1]
                if require_saved_read and snapshot.header["metadata"].get("webui") is not True:
                    return _http_error(404, "session not found")
                return snapshot
            if not require_saved_read:
                return None
            managed = sessions.has_managed_authority
            if self._legacy_thread_history_without_permission_source(key, allow_absent=not managed):
                return None
            # Display files can outlive a deleted source. They do not make a
            # managed session readable again, even for short prompt summaries.
            if managed and sessions.resolve_session_mode(key).state != "active":
                return _http_error(404, "session not found")
        except Exception:
            self._log.exception("workspace thread source read failed")
        return _http_error(503, "session_read_unavailable")

    def _thread_with_controls(
        self,
        request: WsRequest,
        decoded_key: str,
        data: dict[str, Any],
        *,
        snapshot: SourceSnapshot | None,
        scope: WorkspaceScope,
        connection: Any,
        allow_remote_permissions: bool,
        remote_owner: bool,
        stop_target_reader: StopTargetReader | None,
        run_state_reader: Callable[[str], RunState | None] | None,
    ) -> Response:
        result = self._thread_with_controls_payload(
            request,
            decoded_key,
            data,
            snapshot=snapshot,
            scope=scope,
            connection=connection,
            allow_remote_permissions=allow_remote_permissions,
            remote_owner=remote_owner,
            stop_target_reader=stop_target_reader,
            run_state_reader=run_state_reader,
        )
        if isinstance(result, Response):
            return result
        return _http_json_response(
            result,
            accept_encoding=_combined_list_header(request.headers, "Accept-Encoding"),
        )

    def _thread_with_controls_payload(
        self,
        request: WsRequest,
        decoded_key: str,
        data: dict[str, Any],
        *,
        snapshot: SourceSnapshot | None,
        scope: WorkspaceScope,
        connection: Any,
        allow_remote_permissions: bool,
        remote_owner: bool,
        stop_target_reader: StopTargetReader | None,
        run_state_reader: Callable[[str], RunState | None] | None,
    ) -> dict[str, Any] | Response:
        """Read current control state, without using any display transcript facts."""
        # Emit the key only for a session whose Stop target this gateway can
        # derive, which is the same condition the loop uses. A session without a
        # canonical source has no such authority, and an explicit null would tell
        # the client that modern Stop exists and is empty, permanently disabling
        # the legacy Stop path it still needs.
        read_stop_target = stop_target_reader or self.stop_target_for_key
        if snapshot is not None and read_stop_target is not None:
            data["stop_target"] = read_stop_target(
                decoded_key, source_snapshot=snapshot,
            )
        read_run_state = run_state_reader or self.run_state_for_key
        if read_run_state is not None:
            data["run_state"] = read_run_state(decoded_key)
        data["workspace_scope"] = self.workspaces.scope_payload(scope)
        _add_thread_harness_fields(data, snapshot)
        next_scope_fn = getattr(self.workspaces, "next_scope_for_session_key", None)
        next_scope = next_scope_fn(decoded_key) if callable(next_scope_fn) else None
        if isinstance(next_scope, WorkspaceScope):
            data["next_workspace_scope"] = self.workspaces.scope_payload(next_scope)
        if self.session_manager is not None:
            from kohaku.session.next_turn_preferences import NextTurnPreferences

            read_prefs = getattr(
                self.session_manager, "read_next_turn_preferences", None
            )
            prefs = read_prefs(decoded_key) if callable(read_prefs) else None
            if isinstance(prefs, NextTurnPreferences) and prefs.values:
                data["next_turn_preferences"] = prefs.payload()
                if "model_preset" in prefs.values:
                    data["next_model_preset"] = prefs.get("model_preset")
                if "reasoning_effort" in prefs.values:
                    data["next_reasoning_effort"] = prefs.get("reasoning_effort")
            if (
                data.get("view") == "controls"
                and snapshot is not None
                and isinstance(getattr(snapshot, "header", None), dict)
            ):
                from kohaku.session.model_selection import (
                    model_preset_from_metadata,
                    reasoning_effort_from_metadata,
                )

                header_meta = snapshot.header.get("metadata")
                if isinstance(header_meta, dict):
                    typed_meta = cast(dict[str, Any], header_meta)
                    try:
                        data["model_preset"] = model_preset_from_metadata(typed_meta)
                    except ValueError:
                        data["model_preset"] = None
                    effort = reasoning_effort_from_metadata(typed_meta)
                    if effort is not None:
                        data["reasoning_effort"] = effort
        local_permission_projection = (
            connection is not None
            and _is_loopback_host(self.config.host)
            and _is_local_browser_request(connection, request.headers)
        )
        if (
            (local_permission_projection or allow_remote_permissions)
            and self.workspace_access_recovery is not None
            and self.session_manager is not None
        ):
            if snapshot is None:
                if not self._legacy_thread_history_without_permission_source(decoded_key):
                    return _http_error(503, "permission_state_unavailable")
                data["workspace_access_request"] = None
            else:
                try:
                    request_state, permissions, permission_reference = (
                        self.workspace_access_recovery.thread_permission_context(
                            decoded_key.split(":", 1)[1],
                            snapshot,
                            scope=scope,
                            controls_available=(
                                self.workspace_controls_available(connection)
                                if local_permission_projection
                                else allow_remote_permissions and remote_owner
                            ),
                        )
                    )
                    # Projection may discover a durable residual after restart;
                    # resolve the scope again so the Full/retiring label and
                    # its Restricted future-access clamp describe one state.
                    scope = self.workspaces.scope_for_session_key(
                        decoded_key, source_snapshot=snapshot,
                    )
                    data["workspace_permissions"] = permissions
                    data["workspace_scope"] = self.workspaces.scope_payload(
                        scope,
                        permission_reference=permission_reference,
                        permission_retiring=permissions["state"] == "retiring",
                    )
                except Exception:
                    self._log.exception("workspace permission projection failed")
                    return _http_error(503, "permission_state_unavailable")
                data["workspace_access_request"] = request_state
        return data

    def _legacy_thread_history_without_permission_source(
        self, session_key: str, *, allow_absent: bool = True,
    ) -> bool:
        """Allow only absent or strictly parsed legacy history to omit V2 permissions."""
        sessions = self.session_manager
        if sessions is None:
            return False
        try:
            path = sessions.sessions_dir / f"{JsonlSessionStore.storage_key(session_key)}.jsonl"
            has_managed_authority = sessions.has_managed_authority
            if has_managed_authority:
                resolved = sessions.resolve_session_mode(session_key)
                if resolved.state == "absent":
                    return allow_absent and not path.exists()
                if resolved.state != "active" or resolved.mode != "legacy":
                    return False
            if not path.exists():
                return allow_absent and not has_managed_authority
            with sessions.locked_session_files():
                if not path.exists():
                    return False
                legacy = JsonlSessionStore.parse_legacy_bytes(
                    path.read_bytes(),
                    expected_key=session_key,
                )
            return "source_schema_version" not in legacy.metadata
        except Exception:
            return False

    def _handle_file_preview(self, connection: Any, request: WsRequest, key: str) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        from kohaku.session.workspace_access_recovery import WorkspaceAccessActionError

        decoded_key = _decode_api_key(key)
        if decoded_key is None:
            return _http_error(400, "invalid session key")
        if not _is_websocket_channel_session_key(decoded_key):
            return _http_error(404, "session not found")
        query = _parse_query(request.path)
        path = _query_first(query, "path")
        requested_path = path
        if isinstance(path, str) and path.startswith("~/"):
            path = str(Path.home() / path[2:])
        is_probe = _query_first(query, "probe") == "1"
        try:
            scope = self.workspaces.scope_for_session_key(decoded_key)
            focus_owner = self.workspaces.focus_owner
            policy = focus_owner.policy if focus_owner is not None else None
            managed_access = bool(focus_owner is not None and focus_owner.managed)
            local_access = (
                _is_loopback_host(self.config.host)
                and _is_local_browser_request(connection, request.headers)
            )
            # A paired owner device is the same principal as the local browser,
            # so it previews the files the conversation uses instead of being
            # limited to the project root.
            owner_device = bool(getattr(request, "_nanobot_owner_installation", None))
            full_preview_access = local_access or owner_device
            permission_owner = None
            permission_reference = None
            if full_preview_access and self.workspace_access_recovery is not None:
                try:
                    permission_owner, permission_reference = (
                        self.workspace_access_recovery.preview_permission_context(
                            decoded_key.split(":", 1)[1],
                        )
                    )
                except WorkspaceAccessActionError:
                    # A remote owner may have no recovery projection in this
                    # instance; fall back to explicit transcript references
                    # instead of granting the full workspace root.
                    full_preview_access = local_access

            def _run_preview(
                target_path: str | None,
                *,
                referenced_path: Path | None = None,
            ) -> dict[str, Any]:
                if is_probe:
                    return file_preview_availability_payload(
                        target_path,
                        scope=scope,
                        resource_policy=policy,
                        managed_access=managed_access or permission_reference is not None,
                        allow_folder_grants=full_preview_access,
                        permission_owner=permission_owner,
                        permission_reference=permission_reference,
                        restrict_to_root=None if full_preview_access else scope.project_path,
                        referenced_path=referenced_path,
                        session_key=decoded_key,
                    )
                return file_preview_payload(
                    target_path,
                    scope=scope,
                    resource_policy=policy,
                    managed_access=managed_access or permission_reference is not None,
                    allow_folder_grants=full_preview_access,
                    permission_owner=permission_owner,
                    permission_reference=permission_reference,
                    restrict_to_root=None if full_preview_access else scope.project_path,
                    media_url=self.media.sign_authorized_preview_media,
                    referenced_path=referenced_path,
                    session_key=decoded_key,
                )

            try:
                payload = _run_preview(path)
            except WebUIFilePreviewError as direct_err:
                if direct_err.status not in {403, 404}:
                    raise
                canonical_events_loader: (
                    Callable[[Sequence[str]], Mapping[str, Mapping[str, Any]]] | None
                ) = None
                sessions = self.session_manager
                if sessions is not None:
                    saved_source = sessions.read_saved_source_metadata(decoded_key)
                    if saved_source is not None:
                        bound_state = saved_source.state
                        bound_sessions = sessions

                        def _load_canonical_events(
                            event_ids: Sequence[str],
                        ) -> dict[str, dict[str, Any]]:
                            return bound_sessions.read_canonical_events_by_ids(
                                decoded_key,
                                list(event_ids),
                                expected_source=bound_state,
                            )

                        canonical_events_loader = _load_canonical_events
                transcript_lines = read_transcript_lines_for_preview(
                    decoded_key,
                    candidates=(requested_path, path),
                    canonical_events_loader=canonical_events_loader,
                )
                referenced_path = (
                    file_preview_reference(requested_path, transcript_lines)
                    or file_preview_reference(path, transcript_lines)
                )
                resolved_path = path
                if referenced_path is None and isinstance(path, str):
                    resolved_relative = _resolve_relative_preview_path(decoded_key, path)
                    if resolved_relative is not None:
                        resolved_path = resolved_relative
                        extra_lines = read_transcript_lines_for_preview(
                            decoded_key,
                            candidates=(resolved_path,),
                            canonical_events_loader=canonical_events_loader,
                        )
                        referenced_path = file_preview_reference(resolved_path, extra_lines)
                if referenced_path is None:
                    referenced_path = (
                        self._resolve_session_artifact_reference(
                            decoded_key, requested_path, workspace_root=scope.project_path,
                        )
                        or self._resolve_session_artifact_reference(
                            decoded_key, resolved_path, workspace_root=scope.project_path,
                        )
                    )
                if referenced_path is None and resolved_path == path:
                    raise
                payload = _run_preview(resolved_path, referenced_path=referenced_path)
        except WebUIFilePreviewError as e:
            if is_probe and e.status in {400, 403, 404, 415}:
                return _http_json_response({"available": False})
            return _http_error(e.status, e.message)
        except WorkspaceAccessActionError as exc:
            return _http_error(exc.status, exc.message)
        if not is_probe:
            payload = dict(payload)
            payload["local_actions"] = local_access
            if local_access and payload.get("kind") != "directory":
                resolved_str = payload.get("path")
                if isinstance(resolved_str, str) and resolved_str:
                    payload["open_with_apps"] = list_local_open_apps(Path(resolved_str))
        return _http_json_response(payload)

    def _handle_file_preview_open(self, connection: Any, request: WsRequest) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        if not getattr(request, _WEBUI_MUTATION_REQUEST_ATTR, False):
            return _http_error(405, "WebUI file actions require an authenticated WebSocket")
        local_access = (
            _is_loopback_host(self.config.host)
            and _is_local_browser_request(connection, request.headers)
        )
        if not local_access:
            return _http_error(403, "local_ui_required")
        body = _mutation_payload(request)
        if body is None:
            return _http_error(400, "invalid payload")
        raw_session_key = body.get("session_key")
        if not isinstance(raw_session_key, str) or not raw_session_key.strip():
            return _http_error(400, "missing session_key")
        decoded_key = raw_session_key.strip()
        if not _is_websocket_channel_session_key(decoded_key):
            return _http_error(404, "session not found")
        raw_path = body.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return _http_error(400, "missing path")
        raw_action = body.get("action")
        if raw_action not in {"reveal", "open", "open_with"}:
            return _http_error(400, "invalid action")
        action = cast(LocalFileOpenAction, raw_action)
        raw_app_id = body.get("app_id")
        if raw_app_id is not None and not isinstance(raw_app_id, str):
            return _http_error(400, "invalid app_id")
        app_id = raw_app_id.strip() if isinstance(raw_app_id, str) and raw_app_id.strip() else None

        requested_path = raw_path
        path = str(Path.home() / raw_path[2:]) if raw_path.startswith("~/") else raw_path
        from kohaku.session.workspace_access_recovery import WorkspaceAccessActionError

        try:
            scope = self.workspaces.scope_for_session_key(decoded_key)
            focus_owner = self.workspaces.focus_owner
            policy = focus_owner.policy if focus_owner is not None else None
            managed_access = bool(focus_owner is not None and focus_owner.managed)
            permission_owner = None
            permission_reference = None
            if self.workspace_access_recovery is not None:
                try:
                    permission_owner, permission_reference = (
                        self.workspace_access_recovery.preview_permission_context(
                            decoded_key.split(":", 1)[1],
                        )
                    )
                except WorkspaceAccessActionError:
                    pass

            def _resolve_target(
                target_path: str | None,
                *,
                referenced_path: Path | None = None,
            ) -> Path:
                return resolve_file_preview_path(
                    target_path,
                    scope=scope,
                    resource_policy=policy,
                    managed_access=managed_access or permission_reference is not None,
                    allow_folder_grants=True,
                    permission_owner=permission_owner,
                    permission_reference=permission_reference,
                    restrict_to_root=None,
                    referenced_path=referenced_path,
                    session_key=decoded_key,
                )

            try:
                resolved = _resolve_target(path)
            except WebUIFilePreviewError as direct_err:
                if direct_err.status not in {403, 404}:
                    raise
                canonical_events_loader: (
                    Callable[[Sequence[str]], Mapping[str, Mapping[str, Any]]] | None
                ) = None
                sessions = self.session_manager
                if sessions is not None:
                    saved_source = sessions.read_saved_source_metadata(decoded_key)
                    if saved_source is not None:
                        bound_state = saved_source.state
                        bound_sessions = sessions

                        def _load_canonical_events(
                            event_ids: Sequence[str],
                        ) -> dict[str, dict[str, Any]]:
                            return bound_sessions.read_canonical_events_by_ids(
                                decoded_key,
                                list(event_ids),
                                expected_source=bound_state,
                            )

                        canonical_events_loader = _load_canonical_events
                transcript_lines = read_transcript_lines_for_preview(
                    decoded_key,
                    candidates=(requested_path, path),
                    canonical_events_loader=canonical_events_loader,
                )
                referenced_path = (
                    file_preview_reference(requested_path, transcript_lines)
                    or file_preview_reference(path, transcript_lines)
                )
                resolved_path = path
                if referenced_path is None:
                    resolved_relative = _resolve_relative_preview_path(decoded_key, path)
                    if resolved_relative is not None:
                        resolved_path = resolved_relative
                        extra_lines = read_transcript_lines_for_preview(
                            decoded_key,
                            candidates=(resolved_path,),
                            canonical_events_loader=canonical_events_loader,
                        )
                        referenced_path = file_preview_reference(resolved_path, extra_lines)
                if referenced_path is None:
                    referenced_path = (
                        self._resolve_session_artifact_reference(
                            decoded_key, requested_path, workspace_root=scope.project_path,
                        )
                        or self._resolve_session_artifact_reference(
                            decoded_key, resolved_path, workspace_root=scope.project_path,
                        )
                    )
                if referenced_path is None and resolved_path == path:
                    raise
                resolved = _resolve_target(resolved_path, referenced_path=referenced_path)

            result = open_local_file_preview_path(resolved, action=action, app_id=app_id)
        except WebUIFilePreviewError as e:
            return _http_error(e.status, e.message)
        except WorkspaceAccessActionError as exc:
            return _http_error(exc.status, exc.message)
        return _http_json_response(result)

    async def _handle_all_generated_assets(self, request: WsRequest) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        query = _parse_query(request.path)
        raw_limit = _query_first(query, "limit")
        raw_cursor = _query_first(query, "cursor")
        limit = 50
        if raw_limit is not None and raw_limit.strip():
            try:
                limit = int(raw_limit)
            except ValueError:
                return _http_error(400, "invalid limit")
            if not 1 <= limit <= 500:
                return _http_error(400, "invalid limit")
        try:
            payload = await asyncio.to_thread(
                build_generated_asset_library_page,
                get_webui_dir(),
                media_root=get_media_dir(),
                sign_path=lambda path: self.media.sign_media_read(
                    path,
                    allow_folder_grants=False,
                ),
                cursor=raw_cursor,
                limit=limit,
                newest_first=_query_first(query, "order") == "newest",
            )
        except ValueError:
            return _http_error(400, "invalid cursor")
        except Exception:
            self._log.exception("generated asset library projection failed")
            return _http_error(500, "generated_assets_unavailable")
        return _http_json_response(payload, extra_headers=_NO_STORE_HEADERS)

    async def _handle_generated_assets(self, request: WsRequest, key: str) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        decoded_key = _decode_api_key(key)
        if decoded_key is None:
            return _http_error(400, "invalid session key")
        if not _is_websocket_channel_session_key(decoded_key):
            return _http_error(404, "session not found")
        query = _parse_query(request.path)
        raw_limit = _query_first(query, "limit")
        raw_cursor = _query_first(query, "cursor")
        limit: int | None = None
        cursor = 0
        if raw_limit is not None and raw_limit.strip():
            try:
                limit = int(raw_limit)
            except ValueError:
                return _http_error(400, "invalid limit")
            if not 1 <= limit <= 500:
                return _http_error(400, "invalid limit")
        if raw_cursor is not None and raw_cursor.strip():
            try:
                cursor = int(raw_cursor)
            except ValueError:
                return _http_error(400, "invalid cursor")
            if cursor < 0:
                return _http_error(400, "invalid cursor")
        try:
            signature = await asyncio.to_thread(webui_transcript_signature, decoded_key)
            groups = await asyncio.to_thread(
                load_or_build_generated_asset_index,
                decoded_key,
                signature=signature,
                records_loader=lambda: read_transcript_lines(decoded_key),
            )
            payload = build_generated_assets_payload_from_groups(
                groups,
                session_key=decoded_key,
                media_root=get_media_dir(),
                sign_path=lambda path: self.media.sign_media_read(
                    path,
                    allow_folder_grants=False,
                ),
                cursor=cursor,
                limit=limit,
                newest_first=_query_first(query, "order") == "newest",
            )
        except Exception:
            self._log.exception("generated assets projection failed")
            return _http_error(500, "generated_assets_unavailable")
        return _http_json_response(payload, extra_headers=_NO_STORE_HEADERS)

    def _resolve_session_artifact_reference(
        self,
        session_key: str,
        raw_path: str | None,
        *,
        workspace_root: Path | None = None,
    ) -> Path | None:
        if not raw_path or not raw_path.strip():
            return None
        try:
            signature = webui_transcript_signature(session_key)
            indexed = load_or_build_session_artifacts_index(
                session_key,
                signature=signature,
                records_loader=lambda: read_transcript_lines(session_key),
            )
            return resolve_session_artifact_path(
                indexed,
                raw_path,
                workspace_root=workspace_root,
                media_root=get_media_dir(),
                session_key=session_key,
            )
        except Exception:
            self._log.exception("session artifact path resolution failed for {}", session_key)
            return None

    async def _handle_session_artifacts(self, request: WsRequest, key: str) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        decoded_key = _decode_api_key(key)
        if decoded_key is None:
            return _http_error(400, "invalid session key")
        if not _is_websocket_channel_session_key(decoded_key):
            return _http_error(404, "session not found")
        query = _parse_query(request.path)
        raw_limit = _query_first(query, "limit")
        raw_cursor = _query_first(query, "cursor")
        raw_kind = _query_first(query, "kind")
        limit: int | None = 50
        cursor = 0
        kind: SessionArtifactKind | None = None
        if raw_limit is not None and raw_limit.strip():
            try:
                limit = int(raw_limit)
            except ValueError:
                return _http_error(400, "invalid limit")
            if not 1 <= limit <= 200:
                return _http_error(400, "invalid limit")
        if raw_cursor is not None and raw_cursor.strip():
            try:
                cursor = int(raw_cursor)
            except ValueError:
                return _http_error(400, "invalid cursor")
            if cursor < 0:
                return _http_error(400, "invalid cursor")
        if raw_kind is not None and raw_kind.strip():
            candidate_kind = raw_kind.strip().lower()
            if candidate_kind not in {"plan", "document", "media"}:
                return _http_error(400, "invalid kind")
            kind = cast(SessionArtifactKind, candidate_kind)
        try:
            scope = self.workspaces.scope_for_session_key(decoded_key)
            signature = await asyncio.to_thread(webui_transcript_signature, decoded_key)
            indexed = await asyncio.to_thread(
                load_or_build_session_artifacts_index,
                decoded_key,
                signature=signature,
                records_loader=lambda: read_transcript_lines(decoded_key),
            )
            payload = await asyncio.to_thread(
                build_session_artifacts_payload,
                indexed,
                session_key=decoded_key,
                media_root=get_media_dir(),
                workspace_root=scope.project_path,
                sign_path=lambda path: self.media.sign_media_read(
                    path,
                    allow_folder_grants=False,
                ),
                kind=kind,
                cursor=cursor,
                limit=limit,
            )
        except Exception:
            self._log.exception("session artifacts projection failed")
            return _http_error(500, "session_artifacts_unavailable")
        return _http_json_response(dict(payload), extra_headers=_NO_STORE_HEADERS)

    async def _handle_session_automations_async(
        self,
        request: WsRequest,
        key: str,
    ) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        decoded_key = _decode_api_key(key)
        if decoded_key is None:
            return _http_error(400, "invalid session key")
        if not _is_websocket_channel_session_key(decoded_key):
            return _http_error(404, "session not found")
        pending_job_ids = self._pending_automation_ids_for_session(decoded_key)
        payload = await asyncio.to_thread(
            session_automations_payload,
            self.cron_service,
            decoded_key,
            local_trigger_store=self.local_trigger_store,
            pending_job_ids=pending_job_ids,
        )
        return _http_json_response(payload)

    def _handle_session_automations(self, request: WsRequest, key: str) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        decoded_key = _decode_api_key(key)
        if decoded_key is None:
            return _http_error(400, "invalid session key")
        if not _is_websocket_channel_session_key(decoded_key):
            return _http_error(404, "session not found")
        pending_job_ids = self._pending_automation_ids_for_session(decoded_key)
        return _http_json_response(
            session_automations_payload(
                self.cron_service,
                decoded_key,
                local_trigger_store=self.local_trigger_store,
                pending_job_ids=pending_job_ids,
            )
        )

    def _handle_session_delete(self, request: WsRequest, key: str) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        if self.session_manager is None:
            return _http_error(503, "session manager unavailable")
        decoded_key = _decode_api_key(key)
        if decoded_key is None:
            return _http_error(400, "invalid session key")
        if not _is_websocket_channel_session_key(decoded_key):
            return _http_error(404, "session not found")
        if is_archived(decoded_key) or decoded_key == project_home({}).get("home_session_key"):
            return _http_error(409, "home_read_only")
        query = _request_query(request)
        delete_automations = (_query_first(query, "delete_automations") or "").lower()
        automation_jobs = session_automation_jobs(
            self.cron_service,
            decoded_key,
            local_trigger_store=self.local_trigger_store,
        )
        if automation_jobs and delete_automations not in {"1", "true", "yes"}:
            return _http_json_response(
                {
                    "deleted": False,
                    "complete": False,
                    "remaining": [],
                    "blocked_by_automations": True,
                    "automations": serialize_automation_jobs(
                        automation_jobs, cron_service=self.cron_service,
                        trigger_delivery_active=(
                            self.local_trigger_store.delivery_active
                            if self.local_trigger_store is not None else False
                        ),
                    ),
                }
            )
        if automation_jobs:
            cron_jobs = [job for job in automation_jobs if not isinstance(job, LocalTrigger)]
            current_cron_jobs: list[CronJob] = []
            if self.cron_service is not None:
                # Revalidate every exact token before the first destructive call. This
                # prevents a stale later job from deleting a prefix of the cascade.
                # The phase is not a transaction: another process can still race after
                # this fence, so each delete keeps its CAS and reports a 409 without
                # pretending that earlier deletes can be rolled back.
                for job in cron_jobs:
                    try:
                        current = self.cron_service.get_job(job.id)
                    except (
                        CronDefinitionTokenRequiredError,
                        DefinitionStoreConflictError,
                        CronDefinitionConflictError,
                    ) as exc:
                        return _http_error(
                            409,
                            f"automation deletion conflict for {job.id}: {exc}. "
                            "Refresh the session and retry.",
                        )
                    if (
                        current is None
                        or not job.job_instance_id
                        or not job.definition_revision
                        or current.job_instance_id != job.job_instance_id
                        or current.definition_revision != job.definition_revision
                    ):
                        return _http_error(
                            409,
                            f"automation deletion conflict for {job.id}: it changed before deletion. "
                            "Refresh the session and retry.",
                        )
                    current_cron_jobs.append(current)

                for job in current_cron_jobs:
                    try:
                        result = self.cron_service.remove_job(
                            job.id,
                            job_instance_id=job.job_instance_id,
                            definition_revision=job.definition_revision,
                        )
                    except (
                        CronDefinitionTokenRequiredError,
                        DefinitionStoreConflictError,
                        CronDefinitionConflictError,
                    ) as exc:
                        return _http_error(
                            409,
                            f"automation deletion conflict for {job.id}: {exc}. "
                            "Refresh the session and retry.",
                        )
                    if result == "not_found":
                        return _http_error(
                            409,
                            f"automation deletion conflict for {job.id}: it changed before deletion. "
                            "Refresh the session and retry.",
                        )
                    if result == "protected":
                        return _http_error(409, f"automation {job.id} is protected")

            for job in automation_jobs:
                if isinstance(job, LocalTrigger) and self.local_trigger_store is not None:
                    self.local_trigger_store.delete(job.id)
        return _http_json_response(_delete_chat_data(self, decoded_key))

    def delete_home_chat(self, origin: Any, revision: int) -> bool:
        """Home never approves cascading deletion of associated automations."""
        key = origin.session_key
        if not self.session_manager or not _is_websocket_channel_session_key(key):
            return False
        if is_archived(key) or key == project_home({}).get("home_session_key"):
            return False
        if session_automation_jobs(self.cron_service, key, local_trigger_store=self.local_trigger_store):
            return False
        saved = self.session_manager.read_saved_source_metadata(key)
        if (not saved or not origin.same_origin(saved.state) or saved.state.revision != revision
                or saved.has_execution_lease or not saved.webui):
            return False
        result = _delete_chat_data(self, key, expected_source=saved.state)
        if result["deleted"] and not result["complete"]:
            raise RuntimeError("Chat deleted, transcript cleanup incomplete")
        return bool(result["deleted"] and result["complete"])

    # -- Automation routes --------------------------------------------------

    async def _dispatch_automation_routes(
        self,
        request: WsRequest,
        got: str,
    ) -> Response | None:
        if got == "/api/webui/automations":
            return await self._handle_webui_automations_async(request)
        m = re.match(r"^/api/webui/automations/(enable|disable|delete|run|update)$", got)
        if m:
            return await self._handle_webui_automation_action(request, m.group(1))
        return None

    def _pending_cron_job_ids_for_all(self) -> set[str]:
        if self.cron_service is None or self.cron_pending_job_ids is None:
            return set()
        pending: set[str] = set()
        for job in self.cron_service.list_jobs(include_disabled=True):
            session_key = job.payload.session_key
            if not session_key and job.payload.origin_channel and job.payload.origin_chat_id:
                session_key = f"{job.payload.origin_channel}:{job.payload.origin_chat_id}"
            if session_key:
                pending.update(self.cron_pending_job_ids(session_key))
        return pending

    def _pending_local_trigger_ids_for_all(self) -> set[str]:
        if self.local_trigger_store is None or self.local_trigger_pending_ids is None:
            return set()
        pending: set[str] = set()
        for trigger in self.local_trigger_store.list_triggers(include_disabled=True):
            session_key = trigger.session_key
            if not session_key and trigger.channel and trigger.chat_id:
                session_key = f"{trigger.channel}:{trigger.chat_id}"
            if session_key:
                pending.update(self.local_trigger_pending_ids(session_key))
        return pending

    def _pending_automation_ids_for_session(self, session_key: str) -> set[str]:
        pending: set[str] = set()
        if self.cron_pending_job_ids is not None:
            pending.update(self.cron_pending_job_ids(session_key))
        if self.local_trigger_pending_ids is not None:
            pending.update(self.local_trigger_pending_ids(session_key))
        return pending

    def _automation_model_presets(self) -> dict[str, str] | None:
        from kohaku.config.loader import load_config

        try:
            config = self.settings.read(load_config, apply_network_policy=False)
        except ConfigLoadError:
            return None
        return {name: preset.model for name, preset in config.model_presets.items()}

    async def _handle_webui_automations_async(self, request: WsRequest) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        pending_job_ids = self._pending_cron_job_ids_for_all()
        pending_job_ids.update(self._pending_local_trigger_ids_for_all())

        def _build_payload() -> dict[str, Any]:
            return all_automations_payload(
                self.cron_service,
                local_trigger_store=self.local_trigger_store,
                session_manager=self.session_manager,
                pending_job_ids=pending_job_ids,
                model_presets=(
                    self._automation_model_presets()
                    if self.cron_service is not None
                    else None
                ),
            )

        return _http_json_response(await asyncio.to_thread(_build_payload))

    def _handle_webui_automations(self, request: WsRequest) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        pending_job_ids = self._pending_cron_job_ids_for_all()
        pending_job_ids.update(self._pending_local_trigger_ids_for_all())
        return _http_json_response(
            all_automations_payload(
                self.cron_service,
                local_trigger_store=self.local_trigger_store,
                session_manager=self.session_manager,
                pending_job_ids=pending_job_ids,
                model_presets=self._automation_model_presets() if self.cron_service is not None else None,
            )
        )

    async def _handle_webui_automation_action(
        self,
        request: WsRequest,
        action: str,
    ) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        if self.cron_service is None and self.local_trigger_store is None:
            return _http_error(503, "automation service unavailable")

        query = _request_query(request)
        job_id = (_query_first(query, "id") or _query_first(query, "job_id") or "").strip()
        if not job_id:
            return _http_error(400, "missing automation id")
        trigger = self.local_trigger_store.get(job_id) if self.local_trigger_store else None
        if trigger is not None:
            return self._handle_local_trigger_action(request, action, trigger)

        if self.cron_service is None:
            return _http_error(404, "automation not found")
        job = self.cron_service.get_job(job_id)
        if job is None:
            return _http_error(404, "automation not found")
        if job.payload.kind == "system_event":
            return _http_error(403, "system automation is protected")
        if action == "run":
            preset = job.payload.model_preset
            if preset is not None and preset not in (self._automation_model_presets() or {}):
                return _http_error(409, cron_model_preset_unavailable(preset))
            diagnostic = self.cron_service.admission_diagnostic(job)
            if diagnostic:
                return _http_error(409, diagnostic)
        if action == "enable" and not is_bound_cron_job(job):
            return _http_error(409, "automation has no linked chat")

        try:
            if action == "enable":
                if self.cron_service.enable_job(
                    job_id,
                    enabled=True,
                    job_instance_id=job.job_instance_id,
                    definition_revision=job.definition_revision,
                ) is None:
                    return _http_error(404, "automation not found")
            elif action == "disable":
                if self.cron_service.enable_job(
                    job_id,
                    enabled=False,
                    job_instance_id=job.job_instance_id,
                    definition_revision=job.definition_revision,
                ) is None:
                    return _http_error(404, "automation not found")
            elif action == "delete":
                result = self.cron_service.remove_job(
                    job_id,
                    job_instance_id=job.job_instance_id,
                    definition_revision=job.definition_revision,
                )
                if result == "not_found":
                    return _http_error(404, "automation not found")
                if result == "protected":
                    return _http_error(403, "system automation is protected")
            elif action == "run":
                if not job.enabled:
                    return _http_error(409, "automation is disabled")
                if not await self.cron_service.run_job(
                    job_id, force=False, request_id=_query_first(query, "request_id"),
                ):
                    return _http_error(409, "automation execution is unavailable")
            elif action == "update":
                values = _automation_values_from_request(request)
                if values is None:
                    return _http_error(400, "invalid automation update payload")
                parsed = _parse_automation_update(values, current_job=job)
                if isinstance(parsed, str):
                    return _http_error(400, parsed)
                preset = parsed.get("model_preset")
                if isinstance(preset, str) and preset not in (self._automation_model_presets() or {}):
                    return _http_error(400, cron_model_preset_unavailable(preset))
                try:
                    result = self.cron_service.update_job(
                        job_id,
                        **parsed,
                        job_instance_id=job.job_instance_id,
                        definition_revision=job.definition_revision,
                    )
                except ValueError as exc:
                    return _http_error(400, str(exc))
                if result == "not_found":
                    return _http_error(404, "automation not found")
                if result == "protected":
                    return _http_error(403, "system automation is protected")
            else:
                return _http_error(404, "unknown automation action")
        except (
            CronDefinitionTokenRequiredError,
            DefinitionStoreConflictError,
            CronDefinitionConflictError,
        ) as exc:
            return _http_error(
                409,
                f"automation definition conflict: {exc}. Refresh and retry.",
            )
        except (OccurrenceConflictError, SchedulerConflictError, PermissionError, ValueError) as exc:
            return _http_error(409, f"automation admission failed: {exc}")

        return self._handle_webui_automations(request)

    def _handle_local_trigger_action(
        self,
        request: WsRequest,
        action: str,
        trigger: LocalTrigger,
    ) -> Response:
        if self.local_trigger_store is None:
            return _http_error(503, "trigger service unavailable")
        if action == "enable":
            if self.local_trigger_store.enable(trigger.id, enabled=True) is None:
                return _http_error(404, "automation not found")
        elif action == "disable":
            if self.local_trigger_store.enable(trigger.id, enabled=False) is None:
                return _http_error(404, "automation not found")
        elif action == "delete":
            if not self.local_trigger_store.delete(trigger.id):
                return _http_error(404, "automation not found")
        elif action == "run":
            return _http_error(409, "local trigger requires a CLI message")
        elif action == "update":
            values = _automation_values_from_request(request)
            if values is None:
                return _http_error(400, "invalid automation update payload")
            parsed = _parse_local_trigger_update(values)
            if isinstance(parsed, str):
                return _http_error(400, parsed)
            if parsed:
                if self.local_trigger_store.update(trigger.id, **parsed) is None:
                    return _http_error(404, "automation not found")
        else:
            return _http_error(404, "unknown automation action")

        return self._handle_webui_automations(request)

    # -- Media routes -------------------------------------------------------

    async def _dispatch_media_routes(self, request: WsRequest, got: str) -> Response | None:
        m = re.match(r"^/api/media/([A-Za-z0-9_-]+)/([A-Za-z0-9_-]+)$", got)
        if m:
            return await asyncio.to_thread(
                self._handle_media_fetch, m.group(1), m.group(2), request,
            )
        return None

    def _handle_media_fetch(
        self, sig: str, payload: str, request: WsRequest | None = None
    ) -> Response:
        return self.media.serve_signed_media(
            sig,
            payload,
            request=request,
        )

    # -- Directory browser routes -------------------------------------------

    @staticmethod
    def _directory_installation(request: WsRequest) -> str:
        value = getattr(request, "_nanobot_owner_installation", None)
        if isinstance(value, str) and value:
            return value
        return "local"

    async def _dispatch_directory_routes(
        self,
        request: WsRequest,
        got: str,
    ) -> Response | None:
        from kohaku.webui.workspace_directories import DirectoryBrowserError

        if got == "/api/workspace-directories/roots":
            if not self.check_api_token(request):
                return _http_error(401, "Unauthorized")
            try:
                payload = await asyncio.to_thread(self.directory_browser.roots)
            except DirectoryBrowserError as exc:
                return _http_error(exc.status, exc.code)
            return _http_json_response(payload)
        if got == "/api/workspace-directories/list":
            if not self.check_api_token(request):
                return _http_error(401, "Unauthorized")
            query = _parse_query(request.path)
            raw_limit = (_query_first(query, "limit") or "").strip()
            try:
                limit = int(raw_limit) if raw_limit else 50
            except ValueError:
                return _http_error(400, "invalid_limit")
            try:
                payload = await asyncio.to_thread(
                    self.directory_browser.list,
                    root_id=(_query_first(query, "root") or "").strip(),
                    relative_path=(_query_first(query, "path") or "").strip(),
                    cursor=(_query_first(query, "cursor") or "").strip() or None,
                    limit=limit,
                    installation_id=self._directory_installation(request),
                )
            except DirectoryBrowserError as exc:
                return _http_error(exc.status, exc.code)
            return _http_json_response(payload)
        if got == "/api/workspace-directories/resolve":
            if not getattr(request, _WEBUI_MUTATION_REQUEST_ATTR, False):
                return _http_error(405, "WebUI mutations require an authenticated WebSocket")
            if not self.check_api_token(request):
                return _http_error(401, "Unauthorized")
            payload = _mutation_payload(request)
            if not isinstance(payload, dict):
                return _http_error(400, "invalid_directory_request")
            root_id = payload.get("root")
            relative_path = payload.get("path", "")
            policy_revision = payload.get("policy_revision")
            if not isinstance(root_id, str) or not isinstance(policy_revision, str):
                return _http_error(400, "invalid_directory_request")
            if not isinstance(relative_path, str):
                return _http_error(400, "invalid_directory_request")
            try:
                result = await asyncio.to_thread(
                    self.directory_browser.resolve,
                    root_id=root_id,
                    relative_path=relative_path,
                    policy_revision=policy_revision,
                    installation_id=self._directory_installation(request),
                )
            except DirectoryBrowserError as exc:
                return _http_error(exc.status, exc.code)
            return _http_json_response(result)
        return None

    # -- Projects read routes (Increment 1) ---------------------------------

    @staticmethod
    def _parse_projects_bool_param(
        query: dict[str, list[str]],
        name: str,
        *,
        default: bool = False,
    ) -> bool:
        values = query.get(name)
        if values is None:
            return default
        if len(values) != 1:
            raise ValueError(f"duplicate query parameter {name!r}")
        raw = values[0].strip().lower()
        if raw == "true":
            return True
        if raw == "false":
            return False
        raise ValueError(f"{name} must be 'true' or 'false'")

    @staticmethod
    def _map_projects_mutation_error(
        exc: Exception, *, action: str,
    ) -> tuple[int, dict[str, Any]]:
        if isinstance(exc, WorktreeDirtyError):
            return 409, {
                "error": "worktree_dirty", "detail": str(exc),
                "details": {"path": exc.path, "files": exc.files, "total": exc.total},
            }
        if isinstance(exc, WorktreeInUseError):
            return 409, {"error": "worktree_in_use", "detail": str(exc), "details": {}}
        if action == "projects.worktree.remove" and isinstance(exc, WorktreeError):
            return 409, {"error": "worktree_unverified", "detail": str(exc), "details": {}}
        if isinstance(exc, LaunchHeldError):
            return 409, {"error": "launch_held", "detail": str(exc), "details": {}}
        if isinstance(exc, WorkspaceConflictError):
            return 409, {
                "error": exc.code, "detail": str(exc),
                "details": {"allow_manual_overlap_override": bool(exc.assessment.signature)},
            }
        if isinstance(exc, DispatchError):
            return exc.status_code, {"error": exc.code, "detail": str(exc), "details": {}}
        if isinstance(exc, ProjectsMutationError):
            return exc.status_code, {
                "error": exc.error_code,
                "detail": exc.detail,
                "details": exc.details,
            }
        if isinstance(exc, OperationPayloadConflictError):
            return 409, {
                "error": "payload_conflict",
                "detail": str(exc),
                "details": {},
            }
        if isinstance(exc, RevisionConflictError):
            return 409, {
                "error": "revision_conflict",
                "detail": str(exc),
                "details": {},
            }
        if isinstance(exc, ActiveAssignmentConflictError):
            return 409, {
                "error": "reuse_denied",
                "detail": str(exc),
                "details": {
                    "reason_code": "active_assignment_conflict",
                    "requires_fresh_session": True,
                },
            }
        if isinstance(exc, RecordNotFoundError):
            return 404, {
                "error": "not_found",
                "detail": str(exc),
                "details": {},
            }
        if isinstance(
            exc,
            (
                CrossProjectReferenceError,
                WorkStoreInvariantError,
                SharedArtifactValidationError,
                ValueError,
            ),
        ):
            return 400, {
                "error": "invalid_request",
                "detail": str(exc),
                "details": {},
            }
        if isinstance(exc, SharedArtifactAccessError):
            return 403, {
                "error": "forbidden",
                "detail": str(exc),
                "details": {},
            }
        if isinstance(exc, (WorkStoreError, sqlite3.Error, OSError)):
            return 503, {
                "error": "projects_unavailable",
                "detail": str(exc),
                "details": {},
            }
        raise exc

    @staticmethod
    def _parse_projects_mutation_payload(
        request: WsRequest, action: str,
    ) -> tuple[dict[str, Any] | None, tuple[int, dict[str, Any]] | None]:
        ws_payload = _mutation_payload(request)
        if ws_payload is not None:
            encoded = json.dumps(ws_payload, ensure_ascii=False).encode("utf-8")
            if error := mutation_payload_error(action, len(encoded)):
                return None, error
            payload = dict(ws_payload)
        else:
            raw_body: object = getattr(request, "body", b"") or b""
            if isinstance(raw_body, (bytes, bytearray)):
                if error := mutation_payload_error(action, len(raw_body)):
                    return None, error
                text = bytes(raw_body).decode("utf-8", errors="replace").strip()
            elif isinstance(raw_body, str):
                if error := mutation_payload_error(action, len(raw_body.encode("utf-8"))):
                    return None, error
                text = raw_body.strip()
            else:
                return None, (
                    400,
                    {
                        "error": "invalid_request",
                        "detail": "Request body must be a JSON object.",
                        "details": {},
                    },
                )
            if not text:
                payload = {}
            else:
                try:
                    decoded = json.loads(text)
                except json.JSONDecodeError:
                    return None, (
                        400,
                        {
                            "error": "invalid_request",
                            "detail": "Malformed JSON body.",
                            "details": {},
                        },
                    )
                if not isinstance(decoded, dict):
                    return None, (
                        400,
                        {
                            "error": "invalid_request",
                            "detail": "Request body must be a JSON object.",
                            "details": {},
                        },
                    )
                payload = cast(dict[str, Any], decoded)

        header_op_id = _case_insensitive_header(request.headers, "X-Operation-Id")
        if header_op_id.strip():
            clean_header_op_id = header_op_id.strip()
            body_op_id = payload.get("operation_id")
            if body_op_id is not None:
                if not isinstance(body_op_id, str) or body_op_id.strip() != clean_header_op_id:
                    return None, (
                        400,
                        {
                            "error": "invalid_request",
                            "detail": "X-Operation-Id header does not match body operation_id.",
                            "details": {},
                        },
                    )
            payload["operation_id"] = clean_header_op_id
        return payload, None

    @staticmethod
    def _req_str(payload: dict[str, Any], key: str, *, max_length: int = 128) -> str:
        val = payload.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{key} must be a non-empty string")
        if len(val) > max_length:
            raise ValueError(f"{key} must contain at most {max_length} characters")
        return val

    @staticmethod
    def _opt_str(
        payload: dict[str, Any], key: str, *, max_length: int = 128,
    ) -> str | None:
        val = payload.get(key)
        if val is None:
            return None
        if not isinstance(val, str):
            raise ValueError(f"{key} must be a string or null")
        if len(val) > max_length:
            raise ValueError(f"{key} must contain at most {max_length} characters")
        return val

    @staticmethod
    def _req_int(payload: dict[str, Any], key: str) -> int:
        val = payload.get(key)
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"{key} must be an integer")
        return val

    async def _execute_projects_mutation_action(
        self,
        action: str,
        payload: dict[str, Any],
        *,
        actor_id: str,
        owner_authorized: bool,
    ) -> tuple[int, dict[str, Any]]:
        if not owner_authorized:
            return 403, {
                "error": "forbidden",
                "detail": "Owner authorization is required.",
                "details": {},
            }
        if self.projects_mutations is None:
            return 503, {
                "error": "projects_unavailable",
                "detail": self.projects_unavailable_detail
                or "Projects mutation service is unavailable",
                "details": {},
            }
        service = self.projects_mutations
        try:
            operation_id = self._req_str(payload, "operation_id")
            if action.startswith("projects.creation.") or action in {
                "projects.launch.abandon", "projects.worktree.discard", "projects.worktree.remove",
            }:
                if service.creation is None:
                    raise DispatchError("projects_unavailable")
                return 200, await service.creation.execute(action, payload)
            if action in {"projects.dispatch.confirm", "projects.dispatch.withdraw"}:
                dispatcher = service.dispatcher
                if dispatcher is None:
                    raise DispatchError("projects_unavailable")
                # Both clients represent the same owner, including for capacity and withdrawal.
                if action == "projects.dispatch.confirm":
                    if "proposal_id" in payload:
                        if service.creation is None:
                            raise DispatchError("projects_unavailable")
                        if set(payload) - {"project_id"} != {"proposal_id", "decision", "operation_id"}:
                            raise ValueError("Invalid proposal decision fields")
                        decision = await service.creation.decide(
                            self._opt_str(payload, "project_id"),
                            self._req_str(payload, "proposal_id"),
                            self._req_str(payload, "decision"),
                        )
                        return 200, {**decision, "operation_id": operation_id}
                    if str(payload.get("step_id", "")).startswith("prop_"):
                        raise ValueError("Use the proposal decision")
                    if {"actor_id", "expected_start_revision", "confirmed_scope", "home_consent"} & payload.keys():
                        raise ValueError("Dispatch identity is server assigned")
                    request_fields: dict[str, Any] = {**payload, "operation_id": operation_id}
                    result = await dispatcher.confirm_dispatch(**request_fields)
                else:
                    acknowledge = payload.get("acknowledge_uncertain", False)
                    if not isinstance(acknowledge, bool):
                        raise ValueError("acknowledge_uncertain must be a boolean")
                    result = await dispatcher.withdraw_dispatch(
                        operation_id=operation_id,
                        project_id=self._opt_str(payload, "project_id"),
                        action_id=self._req_str(payload, "action_id"),
                        acknowledge_uncertain=acknowledge,
                    )
            elif action == "projects.project.create":
                raw_primary = self._opt_str(payload, "primary_workspace", max_length=4096)
                raw_refs = payload.get("workspace_refs")
                workspace_refs: list[str] = []
                if raw_refs is not None:
                    if not isinstance(raw_refs, list):
                        raise ValueError("workspace_refs must be a list of strings")
                    typed_refs = cast(list[object], raw_refs)
                    if not all(isinstance(item, str) for item in typed_refs):
                        raise ValueError("workspace_refs must be a list of strings")
                    workspace_refs = [cast(str, item) for item in typed_refs]
                    if len(workspace_refs) > 64 or any(len(ref) > 4096 for ref in workspace_refs):
                        raise ValueError("workspace_refs allows at most 64 paths of 4096 characters")
                result = await service.create_project(
                    operation_id=operation_id,
                    name=self._req_str(payload, "name", max_length=512),
                    purpose=self._opt_str(payload, "purpose", max_length=16384) or "",
                    primary_workspace=raw_primary,
                    workspace_refs=workspace_refs,
                    actor_kind="owner",
                    actor_id=actor_id,
                    owner_authorized=owner_authorized,
                )
            elif action == "projects.assignment.attach":
                raw_origin = payload.get("expected_origin")
                if raw_origin is not None and not isinstance(raw_origin, dict):
                    raise ValueError("expected_origin must be an object or null")
                if raw_origin is not None:
                    for field, maximum in _ORIGIN_FIELD_LIMITS:
                        self._req_str(cast(dict[str, Any], raw_origin), field, max_length=maximum)
                result = await service.attach_assignment(
                    operation_id=operation_id,
                    project_id=self._req_str(payload, "project_id"),
                    role=self._req_str(payload, "role", max_length=512),
                    session_key=self._req_str(payload, "session_key", max_length=MAX_SESSION_KEY_CHARS),
                    expected_origin=cast(dict[str, Any] | None, raw_origin),
                    actor_kind="owner",
                    actor_id=actor_id,
                    owner_authorized=owner_authorized,
                )
            elif action == "projects.assignment.end":
                result = await service.end_assignment(
                    operation_id=operation_id,
                    project_id=self._req_str(payload, "project_id"),
                    assignment_id=self._req_str(payload, "assignment_id"),
                    expected_revision=self._req_int(payload, "expected_revision"),
                    actor_kind="owner",
                    actor_id=actor_id,
                    owner_authorized=owner_authorized,
                )
            elif action == "projects.assignment.archive":
                raw_archived = payload.get("archived")
                if not isinstance(raw_archived, bool):
                    raise ValueError("archived must be a boolean")
                result = await service.archive_assignment(
                    operation_id=operation_id,
                    project_id=self._opt_str(payload, "project_id"),
                    assignment_id=self._req_str(payload, "assignment_id"),
                    archived=raw_archived,
                    expected_revision=self._req_int(payload, "expected_revision"),
                    actor_kind="owner",
                    actor_id=actor_id,
                    owner_authorized=owner_authorized,
                )
            elif action == "projects.assignment.reconnect":
                raw_new_origin = payload.get("new_origin")
                if not isinstance(raw_new_origin, dict):
                    raise ValueError("new_origin must be an object")
                for field, maximum in _ORIGIN_FIELD_LIMITS:
                    self._req_str(cast(dict[str, Any], raw_new_origin), field, max_length=maximum)
                result = await service.reconnect_assignment(
                    operation_id=operation_id,
                    project_id=self._req_str(payload, "project_id"),
                    assignment_id=self._req_str(payload, "assignment_id"),
                    expected_revision=self._req_int(payload, "expected_revision"),
                    new_origin=cast(dict[str, Any], raw_new_origin),
                    actor_kind="owner",
                    actor_id=actor_id,
                    owner_authorized=owner_authorized,
                )
            elif action == "projects.artifact.share":
                raw_ttl = payload.get("ttl_seconds")
                if raw_ttl is not None and (
                    isinstance(raw_ttl, bool) or not isinstance(raw_ttl, (int, float))
                ):
                    raise ValueError("ttl_seconds must be a number or null")
                result = await service.share_artifact(
                    operation_id=operation_id,
                    project_id=self._req_str(payload, "project_id"),
                    target_assignment_id=self._req_str(payload, "target_assignment_id"),
                    source_session_key=self._req_str(payload, "source_session_key", max_length=MAX_SESSION_KEY_CHARS),
                    source_path=self._req_str(payload, "source_path", max_length=4096),
                    label=self._opt_str(payload, "label", max_length=512),
                    media_type=self._opt_str(payload, "media_type"),
                    ttl_seconds=float(raw_ttl) if raw_ttl is not None else None,
                    actor_kind="owner",
                    actor_id=actor_id,
                    owner_authorized=owner_authorized,
                )
            elif action == "projects.project.purge":
                result = await service.purge_project(
                    operation_id=operation_id,
                    project_id=self._req_str(payload, "project_id"),
                    confirm_name=self._opt_str(payload, "confirm_name", max_length=512) or "",
                    expected_revision=(self._req_int(payload, "expected_revision")
                                       if payload.get("expected_revision") is not None else None),
                    actor_kind="owner", actor_id=actor_id,
                    owner_authorized=owner_authorized,
                )
            elif action == "projects.artifact.revoke":
                result = await service.revoke_artifact(
                    operation_id=operation_id,
                    project_id=self._req_str(payload, "project_id"),
                    artifact_id=self._req_str(payload, "artifact_id"),
                    reason=self._opt_str(payload, "reason", max_length=16384),
                    actor_kind="owner",
                    actor_id=actor_id,
                    owner_authorized=owner_authorized,
                )
            else:
                return 404, {
                    "error": "not_found",
                    "detail": f"Unknown project mutation action: {action}",
                    "details": {},
                }
        except Exception as exc:
            status_code, err_body = self._map_projects_mutation_error(exc, action=action)
            if status_code >= 500:
                self._log.warning("projects mutation {} failed: {}", action, exc)
            return status_code, err_body

        if self.projects_invalidator is not None and not result.get("replayed", False):
            proj_obj = result.get("project")
            proj_id: object = (
                cast(dict[str, Any], proj_obj).get("id")
                if isinstance(proj_obj, dict)
                else payload.get("project_id")
            )
            asg_obj = result.get("assignment")
            origin_obj = (
                cast(dict[str, Any], asg_obj).get("origin")
                if isinstance(asg_obj, dict)
                else None
            )
            sess_key: object = (
                cast(dict[str, Any], origin_obj).get("session_key")
                if isinstance(origin_obj, dict)
                else payload.get("session_key")
            )
            self.projects_invalidator.notify_work_changed(
                project_id=proj_id if isinstance(proj_id, str) else None,
                session_key=sess_key if isinstance(sess_key, str) else None,
            )
        return 200, result

    @staticmethod
    def _parse_json_mutation_body(
        request: WsRequest,
    ) -> tuple[dict[str, Any] | None, tuple[int, dict[str, Any]] | None]:
        ws_payload = _mutation_payload(request)
        if ws_payload is not None:
            return dict(ws_payload), None
        raw_body: object = getattr(request, "body", b"") or b""
        if isinstance(raw_body, (bytes, bytearray)):
            text = bytes(raw_body).decode("utf-8", errors="replace").strip()
        elif isinstance(raw_body, str):
            text = raw_body.strip()
        else:
            return None, (
                400,
                {
                    "error": "invalid_request",
                    "detail": "Request body must be a JSON object.",
                    "details": {},
                },
            )
        if not text:
            return {}, None
        try:
            decoded = json.loads(text)
        except json.JSONDecodeError:
            return None, (
                400,
                {
                    "error": "invalid_request",
                    "detail": "Malformed JSON body.",
                    "details": {},
                },
            )
        if not isinstance(decoded, dict):
            return None, (
                400,
                {
                    "error": "invalid_request",
                    "detail": "Request body must be a JSON object.",
                    "details": {},
                },
            )
        return cast(dict[str, Any], decoded), None

    async def _execute_superagent_model_routing_update(
        self,
        payload: dict[str, Any],
        *,
        owner_authorized: bool,
    ) -> tuple[int, dict[str, Any]]:
        if not owner_authorized:
            return 403, {
                "error": "forbidden",
                "detail": "Owner authorization is required.",
                "details": {},
            }
        try:
            updated = await asyncio.to_thread(
                self.settings.config.update,
                lambda cfg: superagent_model_routing_payload(
                    update_model_routing_settings(cfg, payload)
                ),
            )
        except ModelRoutingError as exc:
            return 400, {
                "error": exc.error_code,
                "detail": str(exc),
                "details": {},
            }
        if self.settings.refresh_runtime_config is not None:
            self.settings.refresh_runtime_config()
        return 200, updated

    async def _handle_superagent_model_routing_update(
        self,
        connection: Any,
        request: WsRequest,
    ) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        is_ws_mutation = bool(getattr(request, _WEBUI_MUTATION_REQUEST_ATTR, False))
        method = str(getattr(request, "method", "GET") or "GET").upper()
        if not is_ws_mutation and method != "POST":
            return _http_error(
                405,
                "WebUI mutations require an authenticated WebSocket",
            )
        identity = attached_mobile_identity(connection)
        if identity is not None and not bool(getattr(identity, "is_owner", False)):
            return _http_json_response(
                {
                    "error": "forbidden",
                    "detail": "Owner authorization is required.",
                    "details": {},
                },
                status=403,
                extra_headers=_NO_STORE_HEADERS,
            )
        payload, parse_error = self._parse_json_mutation_body(request)
        if parse_error is not None:
            status_code, err_body = parse_error
            return _http_json_response(
                err_body,
                status=status_code,
                extra_headers=_NO_STORE_HEADERS,
            )
        assert payload is not None
        status_code, body = await self._execute_superagent_model_routing_update(
            payload,
            owner_authorized=True,
        )
        return _http_json_response(
            body,
            status=status_code,
            accept_encoding=_combined_list_header(request.headers, "Accept-Encoding"),
            extra_headers=_NO_STORE_HEADERS,
        )

    async def mobile_projects_mutation(
        self,
        identity: Any,
        envelope: Any,
    ) -> dict[str, Any]:
        """Execute a mobile ``MutationEnvelope`` against ``ProjectsMutationService``."""
        action = str(getattr(envelope, "action", "") or "")
        if (
            action not in _PROJECTS_MUTATION_ACTION_PATHS
            and action != _SUPERAGENT_MODEL_ROUTING_ACTION
        ):
            return {
                "status_code": 404,
                "error": "not_found",
                "detail": f"Unknown project mutation action: {action}",
                "details": {},
            }
        is_owner = bool(getattr(identity, "is_owner", False))
        if not is_owner:
            return {
                "status_code": 403,
                "error": "forbidden",
                "detail": "Owner authorization is required.",
                "details": {},
            }
        from kohaku.remote.operations import mobile_mutation_allowed

        scopes = tuple(getattr(identity, "scopes", ()) or ())
        if not mobile_mutation_allowed(scopes, action):
            return {
                "status_code": 403,
                "error": "forbidden",
                "detail": "Missing required mobile scope.",
                "details": {},
            }
        raw_payload = getattr(envelope, "payload", {})
        if not isinstance(raw_payload, dict):
            return {
                "status_code": 400,
                "error": "invalid_request",
                "detail": "Mutation payload must be an object.",
                "details": {},
            }
        payload = dict(cast(dict[str, Any], raw_payload))
        if action == _SUPERAGENT_MODEL_ROUTING_ACTION:
            status_code, body = await self._execute_superagent_model_routing_update(
                payload,
                owner_authorized=True,
            )
            return {"status_code": status_code, **body}
        envelope_id = str(
            getattr(envelope, "request_id", None) or getattr(envelope, "id", "")
        ).strip()
        if envelope_id:
            body_op_id = payload.get("operation_id")
            if body_op_id is not None:
                if not isinstance(body_op_id, str) or body_op_id.strip() != envelope_id:
                    return {
                        "status_code": 400,
                        "error": "invalid_request",
                        "detail": "MutationEnvelope.request_id does not match body operation_id.",
                        "details": {},
                    }
            payload["operation_id"] = envelope_id

        actor_id = str(getattr(identity, "installation_id", "") or "owner")
        status_code, body = await self._execute_projects_mutation_action(
            action,
            payload,
            actor_id=actor_id,
            owner_authorized=True,
        )
        return {"status_code": status_code, **body}

    async def _dispatch_projects_routes(
        self,
        connection: Any,
        request: WsRequest,
        got: str,
    ) -> Response | None:
        if got != "/api/projects" and not got.startswith("/api/projects/"):
            return None

        mutation_action = _PROJECTS_PATH_TO_ACTION.get(got)
        if mutation_action is not None:
            if not self.check_api_token(request):
                return _http_error(401, "Unauthorized")
            is_ws_mutation = bool(getattr(request, _WEBUI_MUTATION_REQUEST_ATTR, False))
            method = str(getattr(request, "method", "GET") or "GET").upper()
            if not is_ws_mutation and method != "POST":
                return _http_error(
                    405,
                    "WebUI mutations require an authenticated WebSocket",
                )
            identity = attached_mobile_identity(connection)
            if identity is not None and not bool(getattr(identity, "is_owner", False)):
                return _http_json_response(
                    {
                        "error": "forbidden",
                        "detail": "Owner authorization is required.",
                        "details": {},
                    },
                    status=403,
                    extra_headers=_NO_STORE_HEADERS,
                )
            payload, parse_error = self._parse_projects_mutation_payload(request, mutation_action)
            if parse_error is not None:
                status_code, err_body = parse_error
                return _http_json_response(
                    err_body,
                    status=status_code,
                    extra_headers=_NO_STORE_HEADERS,
                )
            assert payload is not None
            actor_id = (
                str(getattr(identity, "installation_id", "") or "").strip()
                if identity is not None
                else str(getattr(request, "_nanobot_owner_installation", "") or "").strip()
            ) or "owner"
            status_code, result_body = await self._execute_projects_mutation_action(
                mutation_action,
                payload,
                actor_id=actor_id,
                owner_authorized=True,
            )
            return _http_json_response(
                result_body,
                status=status_code,
                accept_encoding=_combined_list_header(request.headers, "Accept-Encoding"),
                extra_headers=_NO_STORE_HEADERS,
            )

        if got == "/api/projects/export":
            if not self.check_api_token(request):
                return _http_error(401, "Unauthorized")
            identity = attached_mobile_identity(connection)
            if identity is not None:
                return _http_json_response(
                    {"error": "local_required", "detail": "Project downloads require Desktop."},
                    status=403, extra_headers=_NO_STORE_HEADERS,
                )
            if str(getattr(request, "method", "GET") or "GET").upper() != "GET":
                return _http_error(405)
            query = _parse_query(request.path)
            project_id = _query_first(query, "project_id") or ""
            if (set(query) != {"project_id"} or len(query["project_id"]) != 1
                    or re.fullmatch(r"[a-zA-Z0-9._:-]{1,128}", project_id) is None
                    or project_id in {".", ".."}):
                return _http_json_response(
                    {"error": "invalid_query", "detail": "A single valid project_id is required."},
                    status=400, extra_headers=_NO_STORE_HEADERS,
                )
            if self.projects_projection is None:
                return _http_json_response(
                    {"error": "projects_unavailable"}, status=503, extra_headers=_NO_STORE_HEADERS,
                )
            try:
                body = await self.projects_projection.export(project_id)
            except ProjectExportTooLargeError as exc:
                return _http_json_response(
                    {"error": "export_too_large", "detail": str(exc)},
                    status=413, extra_headers=_NO_STORE_HEADERS,
                )
            except RecordNotFoundError as exc:
                return _http_json_response(
                    {"error": "not_found", "detail": str(exc)},
                    status=404, extra_headers=_NO_STORE_HEADERS,
                )
            except (WorkStoreError, sqlite3.Error, OSError, ValueError) as exc:
                return _http_json_response(
                    {"error": "projects_unavailable", "detail": str(exc)},
                    status=503, extra_headers=_NO_STORE_HEADERS,
                )
            return _http_response(
                body, content_type="application/json; charset=utf-8",
                extra_headers=[*_NO_STORE_HEADERS,
                               ("Content-Disposition", f'attachment; filename="project-{project_id}.json"')],
            )

        if got == "/api/projects/overview":
            if not self.check_api_token(request):
                return _http_error(401, "Unauthorized")
            query = _parse_query(request.path)
            if set(query) - {"limit", "cursor", "include_archived"}:
                return _http_json_response(
                    {"error": "invalid_query", "detail": "unexpected query parameter"},
                    status=400,
                    extra_headers=_NO_STORE_HEADERS,
                )
            if any(len(values) != 1 for values in query.values()):
                return _http_json_response(
                    {"error": "invalid_query", "detail": "duplicate query parameter"},
                    status=400,
                    extra_headers=_NO_STORE_HEADERS,
                )
            raw_limit = (_query_first(query, "limit") or "").strip()
            if raw_limit:
                try:
                    limit = int(raw_limit)
                except ValueError:
                    return _http_json_response(
                        {"error": "invalid_limit", "detail": "limit must be an integer"},
                        status=400,
                        extra_headers=_NO_STORE_HEADERS,
                    )
                if limit < 1 or limit > MAX_OVERVIEW_LIMIT:
                    return _http_json_response(
                        {
                            "error": "invalid_limit",
                            "detail": f"limit must be between 1 and {MAX_OVERVIEW_LIMIT}",
                        },
                        status=400,
                        extra_headers=_NO_STORE_HEADERS,
                    )
            else:
                limit = DEFAULT_OVERVIEW_LIMIT
            cursor_raw = _query_first(query, "cursor")
            cursor = cursor_raw.strip() if cursor_raw is not None else None
            if cursor == "":
                return _http_json_response(
                    {"error": "invalid_cursor", "detail": "cursor must not be empty"},
                    status=400,
                    extra_headers=_NO_STORE_HEADERS,
                )
            try:
                include_archived = self._parse_projects_bool_param(
                    query, "include_archived", default=False
                )
            except ValueError as exc:
                return _http_json_response(
                    {"error": "invalid_query", "detail": str(exc)},
                    status=400,
                    extra_headers=_NO_STORE_HEADERS,
                )
            if self.projects_projection is None:
                return _http_json_response(
                    {
                        "error": "projects_unavailable",
                        "detail": self.projects_unavailable_detail
                        or "Projects work store is unavailable",
                    },
                    status=503,
                    extra_headers=_NO_STORE_HEADERS,
                )
            try:
                payload = await self.projects_projection.overview(
                    limit=limit,
                    cursor=cursor,
                    include_archived=include_archived,
                )
            except ValueError as exc:
                return _http_json_response(
                    {"error": "invalid_cursor", "detail": str(exc)},
                    status=400,
                    extra_headers=_NO_STORE_HEADERS,
                )
            except (WorkStoreError, sqlite3.Error, OSError) as exc:
                self._log.warning("projects overview read failed: {}", exc)
                return _http_json_response(
                    {"error": "projects_unavailable", "detail": str(exc)},
                    status=503,
                    extra_headers=_NO_STORE_HEADERS,
                )
            return _http_json_response(
                payload.model_dump(mode="json"),
                accept_encoding=_combined_list_header(request.headers, "Accept-Encoding"),
                extra_headers=_NO_STORE_HEADERS,
            )

        detail_match = re.match(r"^/api/projects/([^/]+)$", got)
        if detail_match is not None:
            if not self.check_api_token(request):
                return _http_error(401, "Unauthorized")
            project_id = unquote(detail_match.group(1))
            if (
                not project_id
                or project_id in {".", ".."}
                or re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", project_id) is None
            ):
                return _http_json_response(
                    {"error": "invalid_project_id", "detail": "invalid project id"},
                    status=400,
                    extra_headers=_NO_STORE_HEADERS,
                )
            query = _parse_query(request.path)
            if set(query) - {"include_history"}:
                return _http_json_response(
                    {"error": "invalid_query", "detail": "unexpected query parameter"},
                    status=400,
                    extra_headers=_NO_STORE_HEADERS,
                )
            try:
                include_history = self._parse_projects_bool_param(
                    query, "include_history", default=False
                )
            except ValueError as exc:
                return _http_json_response(
                    {"error": "invalid_query", "detail": str(exc)},
                    status=400,
                    extra_headers=_NO_STORE_HEADERS,
                )
            if self.projects_projection is None:
                return _http_json_response(
                    {
                        "error": "projects_unavailable",
                        "detail": self.projects_unavailable_detail
                        or "Projects work store is unavailable",
                    },
                    status=503,
                    extra_headers=_NO_STORE_HEADERS,
                )
            try:
                detail = await self.projects_projection.detail(
                    project_id, include_history=include_history
                )
            except (WorkStoreError, sqlite3.Error, OSError) as exc:
                self._log.warning("projects detail read failed for {}: {}", project_id, exc)
                return _http_json_response(
                    {"error": "projects_unavailable", "detail": str(exc)},
                    status=503,
                    extra_headers=_NO_STORE_HEADERS,
                )
            if detail is None:
                return _http_json_response(
                    {"error": "project_not_found"},
                    status=404,
                    extra_headers=_NO_STORE_HEADERS,
                )
            detail_payload = detail.model_dump(mode="json")
            if self.projects_mutations is not None:
                detail_payload["mutations_enabled"] = True
                identity = attached_mobile_identity(connection)
                creation = self.projects_mutations.creation
                owner_read = getattr(request, "_projects_mobile_read_owner", True) and (
                    identity is None or getattr(identity, "is_owner", False)
                )
                if creation and owner_read:
                    detail_payload["creation"] = await creation.detail(project_id)
            return _http_json_response(
                detail_payload,
                accept_encoding=_combined_list_header(request.headers, "Accept-Encoding"),
                extra_headers=_NO_STORE_HEADERS,
            )

        return None

    # -- Misc routes --------------------------------------------------------

    async def _dispatch_misc_routes(
        self, connection: Any, request: WsRequest, got: str
    ) -> Response | None:
        if got == "/api/sessions":
            return await self._handle_sessions_list(request)
        if got == "/api/commands":
            return self._handle_commands(request)
        if got == "/api/workspaces/pick-folder":
            return await self._handle_workspace_folder_picker(connection, request)
        if got == "/api/workspaces":
            return await asyncio.to_thread(self._handle_workspaces, connection, request)
        if got in {
            "/api/workspaces/grants/upsert",
            "/api/workspaces/grants/revoke",
            "/api/workspaces/folders/edit",
            "/api/workspace-directories/resolve",
            "/api/repositories/remember",
            "/api/repositories/forget",
            "/api/repositories/discover",
        }:
            return await self._handle_workspace_management(connection, request, got)
        if got in {
            "/api/workspaces/access/add-folder",
            "/api/workspaces/access/resolve",
            "/api/workspaces/access/continue",
            "/api/workspaces/access/cancel",
            "/api/workspaces/access/allow-once",
        }:
            return await self._handle_workspace_access_action(connection, request, got)
        if got == "/api/workspaces/access/mode":
            return await self._handle_workspace_permission_action(connection, request, got)
        if got == "/api/workspaces/access/prepare-full":
            return await self._handle_workspace_permission_action(connection, request, got)
        if got == "/api/webui/skills/search":
            return await self._handle_webui_skills_search(request)
        if got == "/api/webui/skills/trending":
            return await self._handle_webui_skills_trending(request)
        if got == "/api/webui/skills/trends":
            return await self._handle_webui_skill_trends(request)
        if got == "/api/webui/skills/install":
            return await self._handle_webui_skill_install(connection, request)
        if got == "/api/webui/skills/update":
            return self._handle_webui_skill_update(request)
        if got == "/api/webui/skills/delete":
            return self._handle_webui_skill_delete(connection, request)
        if got == "/api/webui/skills":
            return await asyncio.to_thread(self._handle_webui_skills, request)
        m = re.match(r"^/api/webui/skills/([^/]+)$", got)
        if m:
            return await asyncio.to_thread(
                self._handle_webui_skill_detail, request, m.group(1),
            )
        if got in {"/api/webui/home/history", "/api/webui/home/clear", "/api/webui/home/claim"}:
            if not self.check_api_token(request):
                return _http_error(401, "Unauthorized")
            if getattr(request, "_projects_mobile_read_owner", True) is False or (
                attached_mobile_identity(connection) is not None and not _typed_owner_identity(connection)
            ):
                return _http_json_response({"error": "owner_required"}, status=403)
            if self.session_manager is None or self.projects_mutations is None:
                return _http_error(404, "home_unavailable")
            action = "home." + got.rsplit("/", 1)[1]
            data = _mutation_payload(request) or {}
            if action == "home.history":
                before = _query_first(_request_query(request), "before")
                data = {"before": before} if before else {}
            key = data.get("session_key")
            busy = False
            if action == "home.clear" and isinstance(key, str):
                run = self.run_state_for_key(key) if self.run_state_for_key else None
                busy = bool(
                    (run and run.get("state") != "idle")
                    or (self.live_approvals_for_key and self.live_approvals_for_key(key))
                    or any(item.get("session_key") == key for provider in (self.questions, self.mcp_cards)
                           if provider for item in provider.pending())
                )
                creation = self.projects_mutations.creation
                if creation:
                    busy = busy or await creation.store.run_read(lambda db: bool(db.execute(
                        "SELECT 1 FROM work_proposals WHERE json_extract(source,'$.session_key')=? "
                        "AND (state IN ('sending','uncertain') OR (state='pending' AND expires_at>?)) LIMIT 1",
                        (key, time.time()),
                    ).fetchone()))
            try:
                result = await asyncio.to_thread(
                    home_request, self.session_manager, action, data, busy=busy,
                    issued_key=self.home_candidates.get(connection),
                )
            except (ValueError, OverflowError) as exc:
                return _http_error(409, "home_busy" if str(exc) == "home_busy" else "home_changed")
            except (OSError, sqlite3.Error):
                return _http_error(503, "home_unavailable")
            return _http_json_response(result, extra_headers=_NO_STORE_HEADERS)
        if got == "/api/webui/sidebar-state":
            return await asyncio.to_thread(self._handle_webui_sidebar_state, request)
        if got == "/api/webui/sidebar-state/update":
            return await asyncio.to_thread(
                self._handle_webui_sidebar_state_update, request,
            )
        if got == "/api/desktop/notify":
            return await self._handle_desktop_notify(connection, request)
        return None

    async def _board_request(self, connection: Any, request: WsRequest, path: str) -> Response:
        from kohaku.board import ConflictError
        from kohaku.board.tools import origin

        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        identity = attached_mobile_identity(connection)
        if (identity is not None and not _typed_owner_identity(connection)) or (
            connection is None and not getattr(request, "_nanobot_owner_installation", None)
        ):
            return _http_error(403, "owner_required")
        board = self.board
        if board is None:
            return _http_error(503, "board_unavailable")
        try:
            if path == "/api/board/change":
                payload = _mutation_payload(request)
                if not payload or not getattr(request, _WEBUI_MUTATION_REQUEST_ATTR, False):
                    return _http_error(405, "WebSocket required")
                data = dict(payload)
                action = data.pop("action", "")
                if not isinstance(action, str) or len(json.dumps(data, ensure_ascii=False).encode()) > 98304:
                    return _http_error(400, "invalid_payload")
                result = await asyncio.to_thread(board.mutate, action, data)
                await board.changed(action.split(".")[0], result)
                return _http_json_response(result, extra_headers=_NO_STORE_HEADERS)
            query = _parse_query(request.path)
            kind = query.get("kind", [""])[0]
            offset = max(0, int(query.get("offset", ["0"])[0]))
            rows = await asyncio.to_thread(board.read, kind)
            if kind == "notices":
                key = query.get("session", [""])[0]
                if not key.startswith("websocket:") or self.session_manager is None:
                    return _http_error(400, "invalid_session")
                snapshot = await asyncio.to_thread(self.session_manager.read_existing_canonical_source, key, header_only=True)
                rows = [r for r in rows if snapshot and r["source"] == origin(snapshot[1].state)]
            size = 48 if kind == "alarms" else 10
            page = rows[offset:offset + size]
            if kind in ("reminders", "history"):
                for row in page:
                    source = row.get("source")
                    if not source:
                        continue
                    snapshot = None
                    if self.session_manager is not None:
                        snapshot = await asyncio.to_thread(
                            self.session_manager.read_existing_canonical_source,
                            source["key"], header_only=True,
                        )
                    if not snapshot or source != origin(snapshot[1].state):
                        row.pop("source", None)
            return _http_json_response(
                {"items": page, "more": len(rows) > offset + size},
                extra_headers=_NO_STORE_HEADERS,
            )
        except ConflictError as exc:
            if exc.current is not None:
                return _http_json_response(
                    {"error": str(exc), "current": exc.current},
                    status=409,
                    extra_headers=_NO_STORE_HEADERS,
                )
            return _http_error(409, str(exc))
        except (ValueError, TypeError, OverflowError) as exc:
            return _http_error(409 if "conflict" in str(exc) else 400, str(exc))
        except (sqlite3.Error, OSError):
            return _http_error(503, "board_unavailable")

    async def notify_reminder(self, text: str, tag: str) -> bool:
        result = await self._native_notification("Kohaku", text, "reminder-" + tag, True, {})
        return result.status_code == 200

    async def _handle_desktop_notify(
        self,
        connection: Any,
        request: WsRequest,
    ) -> Response:
        if not getattr(request, _WEBUI_MUTATION_REQUEST_ATTR, False):
            return _http_error(
                405,
                "desktop notifications require an authenticated WebSocket mutation",
            )
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        if not _is_same_origin_request(
            request.headers,
            secure=bool(self.config.ssl_certfile.strip()),
        ):
            return _http_error(403, "cross_origin_denied")
        if not (
            _is_loopback_host(self.config.host)
            and _is_local_browser_request(connection, request.headers)
        ):
            return _http_error(403, "local_ui_required")
        query = _request_query(request)
        title = (query.get("title") or ["Kohaku"])[0].strip()[:120] or "Kohaku"
        body = (query.get("body") or [""])[0].strip()[:500]
        sound = (query.get("sound") or ["true"])[0] == "true"
        tag = (query.get("tag") or [""])[0].strip()[:256]
        return await self._native_notification(title, body, tag, sound, query)

    async def _native_notification(
        self, title: str, body: str, tag: str, sound: bool, query: dict[str, list[str]],
    ) -> Response:
        command = shutil.which("notify-send")
        apple_command = shutil.which("osascript") if command is None and sys.platform == "darwin" else None
        if (query.get("checkOnly") or ["false"])[0] == "true":
            return _http_json_response({"available": bool(command or apple_command)})
        if not body:
            return _http_error(400, "missing notification body")
        if command:
            notification_command = [command, "--app-name=Kohaku", "--category=im.received"]
            if tag:
                notification_command.append(f"--hint=string:x-canonical-private-synchronous:{tag}")
            notification_command.append(
                "--hint=string:sound-name:complete" if sound else "--hint=boolean:suppress-sound:true"
            )
            if self.static_dist_path is not None:
                icon_path = self.static_dist_path / "brand" / "kohaku_icon_192.png"
                if icon_path.is_file():
                    notification_command.extend(["--icon", str(icon_path)])
            notification_command.extend(["--", title, body])
        elif apple_command:
            script = "on run argv\ndisplay notification (item 2 of argv) with title (item 1 of argv)\nend run"
            notification_command = [apple_command, "-e", script, "--", title, body]
        else:
            return _http_error(503, "desktop notifications unavailable")
        def send() -> subprocess.CompletedProcess[bytes]:
            if not (command and tag):
                return subprocess.run(notification_command, capture_output=True, check=False, timeout=5)
            # Notification servers can ignore vendor hints. Reuse the actual
            # server ID and serialize replacements for simultaneous completions.
            with self._desktop_notification_lock:
                options = ["--print-id"]
                previous = self._desktop_notification_ids.get(tag)
                if previous:
                    options.append(f"--replace-id={previous}")
                args = [command, *options, *notification_command[1:]]
                result = subprocess.run(args, capture_output=True, check=False, timeout=5)
                if result.returncode != 0:
                    # Older notify-send versions reject the notification ID options.
                    self._desktop_notification_ids.pop(tag, None)
                    return subprocess.run(notification_command, capture_output=True, check=False, timeout=5)
                value = result.stdout.strip()
                if value.isdigit():
                    self._desktop_notification_ids.pop(tag, None)
                    self._desktop_notification_ids[tag] = int(value)
                    if len(self._desktop_notification_ids) > 256:
                        del self._desktop_notification_ids[next(iter(self._desktop_notification_ids))]
                return result

        try:
            completed = await asyncio.to_thread(send)
        except (OSError, subprocess.SubprocessError):
            self._log.warning("desktop notification command failed", exc_info=True)
            return _http_error(500, "notification failed")
        if completed.returncode != 0:
            self._log.warning(
                "desktop notification command exited with status {}",
                completed.returncode,
            )
            return _http_error(500, "notification failed")
        if "sound" in query:
            return _http_json_response({"ok": True, "nativeSound": bool(command and sound)})
        return _http_json_response({"ok": True})

    async def _handle_workspace_access_action(
        self,
        connection: Any,
        request: WsRequest,
        path: str,
    ) -> Response:
        from kohaku.session.workspace_access_recovery import WorkspaceAccessActionError

        if not getattr(request, _WEBUI_MUTATION_REQUEST_ATTR, False):
            return _http_error(405, "WebUI mutations require an authenticated WebSocket")
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        authorization = self._authorize_local_webui_path(
            connection, request.headers, path,
        )
        if authorization is not None:
            return _http_error(authorization.status, authorization.message)
        owner = self.workspace_access_recovery
        if owner is None:
            return _http_error(503, "access_recovery_unavailable")
        payload = _mutation_payload(request)
        if payload is None:
            return _http_error(400, "invalid_access_request")
        if not self._matches_expected_webui_source(request, payload):
            return _http_error(409, "source_changed")
        try:
            if path == "/api/workspaces/access/add-folder":
                result = owner.add_folder(payload)
            elif path == "/api/workspaces/access/resolve":
                result = owner.resolve(payload)
            elif path == "/api/workspaces/access/cancel":
                result = owner.cancel(payload)
            elif path == "/api/workspaces/access/allow-once":
                result = owner.allow_once(payload)
            else:
                result = await owner.continue_request(payload)
            try:
                await owner.publish(payload["chat_id"], result)
            except Exception:
                self._log.exception("workspace access action committed but event publication failed")
        except WorkspaceAccessActionError as exc:
            return _http_error(exc.status, exc.message)
        except (TypeError, ValueError):
            return _http_error(400, "invalid_access_request")
        except Exception:
            self._log.exception("workspace access action failed")
            return _http_error(503, "access_recovery_unavailable")
        return _http_json_response(dict(result))

    async def _handle_workspace_permission_action(
        self,
        connection: Any,
        request: WsRequest,
        path: str,
    ) -> Response:
        from kohaku.webui.workspaces import WorkspacePermissionActionError

        if not getattr(request, _WEBUI_MUTATION_REQUEST_ATTR, False):
            return _http_error(405, "WebUI mutations require an authenticated WebSocket")
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        authorization = self._authorize_local_webui_path(
            connection,
            request.headers,
            path,
        )
        if authorization is not None:
            return _http_error(authorization.status, authorization.message)
        payload = _mutation_payload(request)
        if payload is None:
            return _http_error(400, "invalid_permission_request")
        if not self._matches_expected_webui_source(request, payload):
            return _http_error(409, "source_changed")
        local_ui = _is_loopback_host(self.config.host) and _is_local_browser_request(
            connection,
            request.headers,
        )
        owner_identity = _typed_owner_identity(connection)
        owner_authorized = owner_identity is not None
        owner_installation_id = (
            owner_identity.installation_id if owner_identity is not None else None
        )
        if not local_ui and not owner_authorized:
            return _http_error(403, "local_ui_required")
        if owner_authorized and payload.get("request_settings_version") != 1:
            return _http_error(409, "update_required")
        if owner_authorized:
            action_name = (
                "workspace.access.prepare_full"
                if path == "/api/workspaces/access/prepare-full"
                else "workspace.access.mode.set"
            )
            permission_failure = await self._authorize_owner_permission(
                connection,
                action_name,
                payload,
            )
            if permission_failure is not None:
                return permission_failure
        try:
            stage_started = time.perf_counter()
            # The mutation parses and rewrites the session source under a
            # store-wide lock. Keep it off the event loop so one switch does not
            # stall every other chat, stream and turn admission.
            if path == "/api/workspaces/access/prepare-full":
                result = await asyncio.to_thread(
                    self.workspaces.prepare_full,
                    payload,
                    local_ui=local_ui,
                    owner_authorized=owner_authorized,
                    owner_installation_id=owner_installation_id,
                )
            else:
                result = await asyncio.to_thread(
                    self.workspaces.set_permission_mode,
                    payload,
                    local_ui=local_ui,
                    owner_authorized=owner_authorized,
                    owner_installation_id=owner_installation_id,
                )
        except WorkspacePermissionActionError as exc:
            return _http_error(exc.status, exc.message)
        except Exception:
            self._log.exception("workspace permission mutation failed")
            return _http_error(503, "permission_state_unavailable")
        self._log_permission_stage(path, stage_started, payload, result)

        if "error" in result:
            await self.bus.publish_event(
                SessionUpdatedEvent(
                    scope="metadata",
                    workspace_scope=result["workspace_scope"],
                    workspace_permissions=result["workspace_permissions"],
                ),
                channel="websocket",
                chat_id=cast(str, payload.get("chat_id")),
            )
            return _http_json_response(dict(result), status=409)
        try:
            await self.bus.publish_event(
                SessionUpdatedEvent(
                    scope="metadata",
                    workspace_scope=result["workspace_scope"],
                    workspace_permissions=result["workspace_permissions"],
                ),
                channel="websocket",
                chat_id=cast(str, payload.get("chat_id")),
            )
        except Exception:
            self._log.exception("workspace mode committed but event publication failed")
        return _http_json_response(dict(result))

    async def _authorize_owner_permission(
        self,
        connection: Any,
        action: str,
        payload: dict[str, Any],
    ) -> Response | None:
        identity = _typed_owner_identity(connection)
        if identity is None:
            return None
        adapter = getattr(self, "owner_permission_adapter", None)
        if adapter is None:
            return _http_error(503, "owner_permission_unavailable")
        token = getattr(connection, "mobile_access_token", None)
        if not isinstance(token, str) or not token:
            return _http_error(401, "missing_access")
        from kohaku.remote.permissions import PermissionAdapterError

        try:
            await asyncio.to_thread(
                adapter.authorize,
                access_token=token,
                installation_id=identity.installation_id,
                action=action,
                payload=payload,
            )
        except PermissionAdapterError as exc:
            return _http_error(exc.status, exc.code)
        except Exception:
            self._log.exception("owner permission adapter failed")
            return _http_error(503, "owner_permission_unavailable")
        return None

    def _owner_grant_payload(
        self,
        request: WsRequest,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Consume a fresh directory-browser token before an owner grant commit.

        The standard grant handler still performs its own revision/authority
        checks; this step replaces a caller-supplied path with the canonical
        path bound to the resolve token so a listing or path swap is not
        authority.
        """
        allowed = {
            "expected_revision",
            "path",
            "file_access",
            "commands",
            "commit_token",
            "root",
            "extent",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError("grant payload has unlisted fields")
        token = payload.get("commit_token")
        root_id = payload.get("root")
        relative = payload.get("path")
        extent = payload.get("extent", "read")
        file_access = payload.get("file_access")
        commands = payload.get("commands")
        if not isinstance(token, str) or not isinstance(root_id, str):
            raise ValueError("grant commit is missing token/root")
        if not isinstance(relative, str) or not isinstance(extent, str):
            raise ValueError("grant commit is missing path/extent")
        if file_access not in {"read_only", "read_write"}:
            raise ValueError("grant commit has an invalid access extent")
        expected_extent = "write" if file_access == "read_write" else "read"
        if extent != expected_extent:
            raise ValueError("grant commit extent does not match file access")
        if not isinstance(commands, bool):
            raise ValueError("grant commit commands must be boolean")
        if extent == "read" and commands:
            raise ValueError("a read grant cannot request commands")
        installation = self._directory_installation(request)
        resolved = self.directory_browser.consume_commit_token(
            token,
            installation_id=installation,
            root_id=root_id,
            relative_path=relative,
            extent=extent,
        )
        cleaned = {
            "expected_revision": payload.get("expected_revision"),
            "path": resolved["canonical_path"],
            "file_access": file_access,
            "commands": commands,
        }
        return cleaned

    def _matches_expected_webui_source(
        self,
        request: WsRequest,
        payload: dict[str, object],
    ) -> bool:
        if not hasattr(request, _WEBUI_EXPECTED_SOURCE_BINDING_ATTR):
            return True
        expected = getattr(request, _WEBUI_EXPECTED_SOURCE_BINDING_ATTR)
        chat_id = payload.get("chat_id")
        if not isinstance(chat_id, str):
            return False
        try:
            from kohaku.webui.session_identity import webui_session_key

            key = webui_session_key(chat_id)
            session_manager = self.session_manager
            if session_manager is None:
                return False
            if expected is None:
                return session_manager.resolve_session_mode(key).state == "absent"
            if not isinstance(expected, dict):
                return False
            backend = session_manager.source_backend(key)
            if backend is None:
                return False
            state = backend.source.load_source_snapshot(key).state
        except Exception:
            return False
        return expected == {
            "store_identity": state.store_identity,
            "incarnation": state.incarnation,
            "generation": state.generation,
        }

    def _handle_commands(self, request: WsRequest) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        return _http_json_response({"commands": builtin_command_palette()})

    def _handle_workspaces(self, connection: Any, request: WsRequest) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        management_available = (
            _is_loopback_host(self.config.host)
            and _is_local_browser_request(connection, request.headers)
        )
        return _http_json_response(
            self.workspaces.payload(
                controls_available=self.workspace_controls_available(connection),
                folder_picker_available=self.workspace_folder_picker_available(
                    connection,
                    request,
                ),
                management_available=management_available,
            )
        )

    async def _handle_workspace_management(
        self,
        connection: Any,
        request: WsRequest,
        path: str,
    ) -> Response:
        if not getattr(request, _WEBUI_MUTATION_REQUEST_ATTR, False):
            return _http_error(405, "WebUI mutations require an authenticated WebSocket")
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        authorization = self._authorize_local_webui_path(
            connection, request.headers, path,
        )
        if authorization is not None:
            return _http_error(authorization.status, authorization.message)
        raw_payload = getattr(request, _WEBUI_MUTATION_PAYLOAD_ATTR, None)
        if not isinstance(raw_payload, dict):
            return _http_error(400, "invalid management payload")
        payload = cast(dict[str, Any], raw_payload)
        owner_identity = _typed_owner_identity(connection)
        owner_authorized = owner_identity is not None
        if path == "/api/workspaces/grants/upsert" and owner_authorized:
            permission_failure = await self._authorize_owner_permission(
                connection,
                "workspace.grant.upsert",
                payload,
            )
            if permission_failure is not None:
                return permission_failure
            try:
                payload = self._owner_grant_payload(request, payload)
            except Exception as exc:
                from kohaku.webui.workspace_directories import DirectoryBrowserError

                if isinstance(exc, DirectoryBrowserError):
                    return _http_error(exc.status, exc.code)
                return _http_error(400, "invalid_grant_commit")
        grant_receipt: WorkspaceGrantReceipt | None = None
        try:
            if path == "/api/workspaces/grants/upsert":
                _require_payload_keys(payload, {"expected_revision", "path", "file_access", "commands"})
                grant_receipt = self.workspaces.upsert_grant_with_receipt(payload)
            elif path == "/api/workspaces/grants/revoke":
                _require_payload_keys(payload, {"expected_revision", "path"})
                self.workspaces.revoke_grant(payload)
            elif path == "/api/workspaces/folders/edit":
                self.workspaces.edit_folder(payload)
            elif path == "/api/repositories/remember":
                _require_payload_keys(payload, {"entry"})
                self.workspaces.remember_repository(payload)
            elif path == "/api/repositories/forget":
                _require_payload_keys(payload, {"name"})
                name = payload.get("name")
                if not isinstance(name, str):
                    raise ValueError("name must be a string")
                self.workspaces.forget_repository(name)
            elif path == "/api/repositories/discover":
                _require_payload_keys(payload, {"path"})
                discovery_path = payload.get("path")
                if not isinstance(discovery_path, str):
                    raise ValueError("path must be a string")
                result = self.workspaces.discover_repositories(
                    discovery_path,
                    trusted_ui=True,
                )
                return _http_json_response({**result})
            else:
                return _http_error(404, "unknown workspace management action")
        except FolderEditIncompleteError:
            return _http_error(503, "folder_metadata_saved_access_pending")
        except CatalogRevisionConflictError:
            return _http_error(409, "catalog_changed")
        except GrantRevisionConflictError:
            return _http_error(409, "grants_changed")
        except NativeProcessesUnknownError:
            return _http_error(409, "native_processes_unknown")
        except NativeProcessesActiveError:
            return _http_error(409, "native_processes_active")
        except RepositoryInUseError:
            return _http_error(409, "repository_in_use")
        except FolderGrantsUnavailableError:
            return _http_error(503, "folder_grants_unavailable")
        except PermissionError as exc:
            if str(exc) == "folder_access_required":
                return _http_error(403, "folder_access_required")
            return _http_error(403, "local_ui_required")
        except (ValueError, TypeError) as exc:
            return _http_error(400, str(exc) or "invalid management payload")
        except Exception:
            self._log.exception("workspace management mutation failed")
            return _http_error(500, "workspace management mutation failed")

        try:
            await self._broadcast_workspace_metadata()
            response_payload = self.workspaces.payload(
                controls_available=self.workspace_controls_available(connection),
                folder_picker_available=self.workspace_folder_picker_available(connection, request),
                management_available=True,
            )
            if grant_receipt is not None:
                response_payload["grant_receipt"] = grant_receipt
        except FolderGrantsUnavailableError:
            return _http_error(503, "folder_grants_unavailable")
        except Exception:
            self._log.exception("workspace management response construction failed")
            return _http_error(500, "workspace management mutation failed")
        return _http_json_response(response_payload)

    async def _broadcast_workspace_metadata(self) -> None:
        if self.session_manager is None:
            return
        for session in self.session_manager.list_sessions():
            key = session["key"]
            if not is_webui_session_key(key):
                continue
            chat_id = key.split(":", 1)[1]
            scope = self.workspaces.scope_for_session_key(key)
            await self.bus.publish_event(
                SessionUpdatedEvent(
                    scope="metadata",
                    workspace_scope=self.workspaces.scope_payload(scope),
                ),
                channel="websocket",
                chat_id=chat_id,
            )

    async def _handle_workspace_folder_picker(
        self,
        connection: Any,
        request: WsRequest,
    ) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        if not self.workspace_folder_picker_available(connection, request):
            return _http_error(403, "native folder picker is unavailable for this connection")
        if self._folder_picker_lock.locked():
            return _http_error(409, "native folder picker is already open")
        try:
            async with self._folder_picker_lock:
                path = await pick_native_folder()
        except NativeFolderPickerError as exc:
            return _http_error(503, str(exc))
        return _http_json_response({"path": path})

    def _handle_webui_skills(self, request: WsRequest) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        return _http_json_response(
            webui_skills_payload(
                self.skills_workspace_path,
                disabled_skills=self.disabled_skills,
                context_manager=self.skills_context_manager,
                resource_policy=self.skills_resource_policy,
            )
        )

    async def _handle_webui_skills_search(self, request: WsRequest) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        params = _parse_query(request.path)
        query = _query_first(params, "q") or ""
        provider = _query_first(params, "provider") or "all"
        try:
            payload = await search_marketplace_skills(
                query,
                self.skills_workspace_path,
                provider=provider,
                context_manager=self.skills_context_manager,
                resource_policy=self.skills_resource_policy,
            )
        except SkillsMarketplaceError as exc:
            return _http_error(exc.status, exc.message)
        except Exception:
            self._log.exception("skills marketplace search failed")
            return _http_error(500, "skills marketplace search failed")
        return _http_json_response(payload)

    async def _handle_webui_skills_trending(self, request: WsRequest) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        provider = _query_first(_parse_query(request.path), "provider") or "all"
        try:
            payload = await trending_marketplace_skills(
                self.skills_workspace_path,
                provider=provider,
                context_manager=self.skills_context_manager,
                resource_policy=self.skills_resource_policy,
            )
        except SkillsMarketplaceError as exc:
            return _http_error(exc.status, exc.message)
        except Exception:
            self._log.exception("skills marketplace trending lookup failed")
            return _http_error(500, "skills marketplace trending lookup failed")
        return _http_json_response(payload)

    async def _handle_webui_skill_trends(self, request: WsRequest) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        skill_ids = _parse_query(request.path).get("id", [])
        try:
            payload = await marketplace_skill_trends(skill_ids)
        except Exception:
            self._log.exception("skills.sh trend history lookup failed")
            return _http_error(500, "skills.sh trend history lookup failed")
        return _http_json_response(payload)

    async def _handle_webui_skill_install(
        self,
        connection: Any,
        request: WsRequest,
    ) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        if not self._allow_webui_package_install(connection, request):
            return _http_error(403, "remote skill installation is disabled")
        if self._skill_install_lock.locked():
            return _http_error(409, "another skill installation is already in progress")

        query = _request_query(request)
        provider = _query_first(query, "provider") or "skills_sh"
        source = _query_first(query, "source") or ""
        skill_id = _query_first(query, "skill") or ""
        version = _query_first(query, "version") or ""
        async with self._skill_install_lock:
            try:
                action = await install_marketplace_skill(
                    source,
                    skill_id,
                    self.skills_workspace_path,
                    provider=provider,
                    version=version,
                    context_manager=self.skills_context_manager,
                    resource_policy=self.skills_resource_policy,
                )
            except SkillsMarketplaceError as exc:
                return _http_error(exc.status, exc.message)
            except Exception:
                self._log.exception("skill installation failed")
                return _http_error(500, "skill installation failed")
        return _http_json_response({
            **webui_skills_payload(
                self.skills_workspace_path,
                disabled_skills=self.disabled_skills,
                context_manager=self.skills_context_manager,
                resource_policy=self.skills_resource_policy,
            ),
            "last_action": action,
        })

    def _allow_webui_package_install(self, connection: Any, request: WsRequest) -> bool:
        if _is_local_browser_request(connection, request.headers):
            return True
        try:
            return bool(
                self.settings.config.load().tools.webui_allow_remote_package_install
            )
        except Exception:
            self._log.exception("failed to load remote package install policy")
            return False

    def _handle_webui_skill_update(self, request: WsRequest) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        query = _request_query(request)
        name = _query_first(query, "name") or ""
        raw_enabled = (_query_first(query, "enabled") or "").lower()
        if raw_enabled not in {"true", "false"}:
            return _http_error(400, "enabled must be true or false")
        try:
            action = self.settings.config.run_serialized(
                lambda config_path: set_webui_skill_enabled(
                    self.skills_workspace_path,
                    name,
                    enabled=raw_enabled == "true",
                    disabled_skills=self.disabled_skills,
                    config_path=config_path,
                    context_manager=self.skills_context_manager,
                    resource_policy=self.skills_resource_policy,
                )
            )
        except SkillManagementError as exc:
            return _http_error(exc.status, exc.message)
        self._apply_skill_state()
        return _http_json_response({
            **webui_skills_payload(
                self.skills_workspace_path,
                disabled_skills=self.disabled_skills,
                context_manager=self.skills_context_manager,
                resource_policy=self.skills_resource_policy,
            ),
            "last_action": action,
        })

    def _handle_webui_skill_delete(
        self,
        connection: Any,
        request: WsRequest,
    ) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        if not _is_local_browser_request(connection, request.headers):
            return _http_error(403, "remote skill deletion is disabled")
        name = _query_first(_request_query(request), "name") or ""
        try:
            action = self.settings.config.run_serialized(
                lambda config_path: delete_webui_skill(
                    self.skills_workspace_path,
                    name,
                    disabled_skills=self.disabled_skills,
                    config_path=config_path,
                    context_manager=self.skills_context_manager,
                    resource_policy=self.skills_resource_policy,
                )
            )
        except SkillManagementError as exc:
            return _http_error(exc.status, exc.message)
        self._apply_skill_state()
        return _http_json_response({
            **webui_skills_payload(
                self.skills_workspace_path,
                disabled_skills=self.disabled_skills,
                context_manager=self.skills_context_manager,
                resource_policy=self.skills_resource_policy,
            ),
            "last_action": action,
        })

    def _apply_skill_state(self) -> None:
        if self.skill_state_action is not None:
            self.skill_state_action(set(self.disabled_skills))

    def _handle_webui_skill_detail(self, request: WsRequest, raw_name: str) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        from urllib.parse import unquote

        name = unquote(raw_name)
        if not name or "/" in name or "\\" in name:
            return _http_error(400, "invalid skill name")
        payload = webui_skill_detail_payload(
            self.skills_workspace_path,
            name,
            disabled_skills=self.disabled_skills,
            context_manager=self.skills_context_manager,
            resource_policy=self.skills_resource_policy,
        )
        if payload is None:
            return _http_error(404, "skill not found")
        return _http_json_response(payload)

    def _handle_webui_sidebar_state(self, request: WsRequest) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        if self.projects_mutations is not None and self.session_manager is not None:
            try:
                home_request(self.session_manager, "home.history", {})
            except (OSError, sqlite3.Error, ValueError):
                return _http_error(503, "home_unavailable")
        return _http_json_response(read_webui_sidebar_state())

    def _handle_webui_sidebar_state_update(self, request: WsRequest) -> Response:
        if not self.check_api_token(request):
            return _http_error(401, "Unauthorized")
        payload = _mutation_payload(request)
        state_value = payload.get("state") if payload is not None else None
        if state_value is None:
            return _http_error(400, "missing state")
        if not isinstance(state_value, dict):
            return _http_error(400, "state must be an object")
        try:
            state = write_webui_sidebar_state(cast(dict[str, Any], state_value))
        except ValueError as e:
            return _http_error(400, str(e))
        except OSError:
            self._log.exception("failed to write webui sidebar state")
            return _http_error(500, "failed to write sidebar state")
        return _http_json_response(state)

    # -- Static file serving ------------------------------------------------

    def _serve_static(
        self,
        request_path: str,
        *,
        accept_encoding: str = "",
    ) -> Response | None:
        assert self.static_dist_path is not None
        rel = request_path.lstrip("/")
        if not rel:
            rel = "index.html"
        if ".." in rel.split("/") or rel.startswith("/"):
            return _http_error(403, "Forbidden")
        candidate = (self.static_dist_path / rel).resolve()
        try:
            candidate.relative_to(self.static_dist_path)
        except ValueError:
            return _http_error(403, "Forbidden")
        if not candidate.is_file():
            # Hashed Vite assets under /assets/ must 404 when absent (e.g. after
            # a rebuild replaces old chunks) rather than serving index.html with
            # text/html, which causes confusing MIME errors on dynamic imports.
            if rel.startswith("assets/"):
                return _http_error(404, "Not Found")
            index = self.static_dist_path / "index.html"
            if index.is_file():
                candidate = index
            else:
                return None
        ctype, _ = mimetypes.guess_type(candidate.name)
        if ctype is None:
            ctype = "application/octet-stream"
        utf8_text = ctype.startswith("text/") or ctype in {
            "application/javascript",
            "application/json",
        }
        compressible = utf8_text or ctype == "image/svg+xml"
        response_path = candidate
        extra_headers: list[tuple[str, str]] = []
        if compressible:
            extra_headers.append(("Vary", "Accept-Encoding"))
            gzip_candidate = candidate.with_name(f"{candidate.name}.gz")
            if _accepts_gzip(accept_encoding) and gzip_candidate.is_file():
                response_path = gzip_candidate
                extra_headers.append(("Content-Encoding", "gzip"))
        try:
            body = response_path.read_bytes()
        except OSError as e:
            self._log.warning("static: failed to read {}: {}", response_path, e)
            return _http_error(500, "Internal Server Error")
        if utf8_text:
            ctype = f"{ctype}; charset=utf-8"
        if candidate.name == "index.html":
            cache = "no-cache"
        else:
            cache = "public, max-age=31536000, immutable"
        return _http_response(
            body,
            status=200,
            content_type=ctype,
            extra_headers=[("Cache-Control", cache), *extra_headers],
        )


def _automation_values_from_request(request: WsRequest) -> dict[str, Any] | None:
    payload = _mutation_payload(request)
    if payload is None or "values" not in payload:
        return {}
    values = payload.get("values")
    return cast(dict[str, Any], values) if isinstance(values, dict) else None


def _parse_automation_update(
    values: dict[str, Any],
    *,
    current_job: CronJob | None = None,
) -> dict[str, Any] | str:
    update: dict[str, Any] = {}
    if "name" in values:
        raw_name = values.get("name")
        if not isinstance(raw_name, str):
            return "name must be a string"
        name = raw_name.strip()
        if not name:
            return "name cannot be empty"
        update["name"] = name
    if "message" in values:
        raw_message = values.get("message")
        if not isinstance(raw_message, str):
            return "message must be a string"
        message = raw_message.strip()
        if not message:
            return "message cannot be empty"
        update["message"] = message
    if "model_preset" in values:
        preset = values["model_preset"]
        if preset is not None and (
            not isinstance(preset, str) or not preset or preset != preset.strip()
        ):
            return "model_preset must be a non-empty preset name or null"
        update["model_preset"] = preset
    if "schedule" in values:
        raw_schedule = values.get("schedule")
        if not isinstance(raw_schedule, dict):
            return "schedule must be an object"
        parsed_schedule = _parse_automation_schedule(cast(dict[str, Any], raw_schedule))
        if isinstance(parsed_schedule, str):
            return parsed_schedule
        if current_job is not None and _schedule_matches_job(parsed_schedule, current_job):
            return update
        schedule_error = _validate_automation_schedule(parsed_schedule)
        if schedule_error:
            return schedule_error
        update["schedule"] = parsed_schedule
        update["delete_after_run"] = parsed_schedule.kind == "at"
    return update


def _parse_local_trigger_update(values: dict[str, Any]) -> dict[str, Any] | str:
    update: dict[str, Any] = {}
    if "name" in values:
        raw_name = values.get("name")
        if not isinstance(raw_name, str):
            return "name must be a string"
        name = raw_name.strip()
        if not name:
            return "name cannot be empty"
        update["name"] = name
    forbidden = [key for key in ("message", "schedule", "model_preset") if key in values]
    if forbidden:
        return "local trigger updates only support name"
    return update


def _parse_automation_schedule(values: dict[str, Any]) -> CronSchedule | str:
    raw_kind = values.get("kind")
    if not isinstance(raw_kind, str):
        return "schedule kind must be a string"
    kind = raw_kind.strip()
    if kind == "every":
        every_ms = _positive_int(values.get("every_ms"))
        if every_ms is None:
            return "every schedule requires positive every_ms"
        return CronSchedule(kind="every", every_ms=every_ms)
    if kind == "cron":
        raw_expr = values.get("expr")
        if not isinstance(raw_expr, str):
            return "cron schedule requires expr"
        expr = raw_expr.strip()
        if not expr:
            return "cron schedule requires expr"
        raw_tz = values.get("tz")
        if raw_tz is not None and not isinstance(raw_tz, str):
            return "cron schedule timezone must be a string"
        tz = raw_tz.strip() if isinstance(raw_tz, str) else ""
        return CronSchedule(kind="cron", expr=expr, tz=tz or None)
    if kind == "at":
        at_ms = _positive_int(values.get("at_ms"))
        if at_ms is None:
            return "one-time schedule requires positive at_ms"
        return CronSchedule(kind="at", at_ms=at_ms)
    return "unknown schedule kind"


def _schedule_matches_job(schedule: CronSchedule, job: CronJob) -> bool:
    current = job.schedule
    if schedule.kind != current.kind:
        return False
    if schedule.kind == "at":
        return schedule.at_ms == current.at_ms
    if schedule.kind == "every":
        return schedule.every_ms == current.every_ms
    if schedule.kind == "cron":
        return (schedule.expr or "") == (current.expr or "") and (
            schedule.tz or None
        ) == (current.tz or None)
    return False


def _validate_automation_schedule(schedule: CronSchedule) -> str | None:
    if schedule.kind == "at":
        if not schedule.at_ms or schedule.at_ms <= int(time.time() * 1000):
            return "one-time schedule must be in the future"
        return None
    if schedule.kind != "cron":
        return None

    try:
        from datetime import datetime
        from zoneinfo import ZoneInfo

        from croniter import croniter

        tz = ZoneInfo(schedule.tz) if schedule.tz else datetime.now().astimezone().tzinfo
        base = datetime.now(tz=tz)
        croniter(cast(str, schedule.expr), base).get_next(datetime)
    except Exception:
        return "cron schedule is invalid"
    return None


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _updated_at_sort_value(value: object) -> float:
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value:
        try:
            from datetime import datetime

            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0
    return 0.0


@dataclass(frozen=True, slots=True)
class _ChildAncestry:
    parent_key: str
    root_key: str
    child_snapshot: SourceSnapshot | None
    child_state: SourceState | None
    parent_state: SourceState | None
    root_state: SourceState | None


def _child_page_limit(value: str | None, *, default: int) -> int:
    if value is None or not value.strip():
        return default
    try:
        requested = int(value)
    except ValueError:
        raise ValueError("invalid page limit") from None
    if requested <= 0:
        raise ValueError("invalid page limit")
    return min(1000, requested)


def _source_state_reference(value: object, *, key: str) -> SourceState | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("child source reference is malformed")
    data = cast(Mapping[str, Any], value)
    store_identity = data.get("store_identity")
    session_key = data.get("session_key")
    incarnation = data.get("incarnation")
    generation = data.get("generation")
    revision = data.get("revision", 0)
    checkpoint_id = data.get("checkpoint_id")
    checkpoint_fingerprint = data.get("checkpoint_fingerprint", "")
    if (
        not isinstance(store_identity, str)
        or not store_identity
        or session_key != key
        or not isinstance(incarnation, str)
        or not incarnation
        or type(generation) is not int
        or generation < 0
        or type(revision) is not int
        or revision < 0
        or (checkpoint_id is not None and not isinstance(checkpoint_id, str))
        or not isinstance(checkpoint_fingerprint, str)
    ):
        raise ValueError("child source reference is malformed")
    return SourceState(
        store_identity=store_identity,
        session_key=key,
        incarnation=incarnation,
        revision=revision,
        generation=generation,
        checkpoint_id=checkpoint_id,
        checkpoint_fingerprint=checkpoint_fingerprint,
    )


def _current_source_snapshot(
    session_manager: SessionManager,
    key: str,
) -> SourceSnapshot | None:
    backend = session_manager.source_backend(key)
    if backend is None:
        return None
    try:
        return backend.source.load_source_snapshot(key)
    except Exception:
        return None


def _source_snapshot_matches(
    snapshot: SourceSnapshot | None,
    expected: SourceState | None,
) -> bool:
    return bool(snapshot is not None and expected is not None and snapshot.state.same_origin(expected))


def _load_child_ancestry(
    session_manager: SessionManager,
    child_key: str,
    payload: Mapping[str, Any],
    *,
    source_snapshots: dict[str, SourceSnapshot | None] | None = None,
    session_snapshots: dict[str, Any] | None = None,
) -> _ChildAncestry:
    """Validate one exact current parent chain and load its source snapshots once."""
    snapshots = source_snapshots if source_snapshots is not None else {}
    sessions = session_snapshots if session_snapshots is not None else {}

    def snapshot_for(key: str) -> SourceSnapshot | None:
        if key not in snapshots:
            snapshots[key] = _current_source_snapshot(session_manager, key)
        return snapshots[key]

    def session_snapshot_for(key: str) -> Any:
        if key not in sessions:
            sessions[key] = session_manager.read_session_snapshot(key)
        return sessions[key]

    child_ref = _source_state_reference(payload.get("source_state"), key=child_key)
    child_snapshot: SourceSnapshot | None = None
    if child_ref is None and snapshot_for(child_key) is not None:
        raise ValueError("canonical child source reference is missing")
    if child_ref is not None:
        child_snapshot = snapshot_for(child_key)
        if not _source_snapshot_matches(child_snapshot, child_ref):
            raise ValueError("child source lifetime changed")

    first_parent = payload.get("parent_key")
    if not isinstance(first_parent, str) or not first_parent:
        raise ValueError("child parent reference is missing")
    parent_ref_for_child = _source_state_reference(
        payload.get("parent_source_state"),
        key=first_parent,
    )
    if session_snapshot_for(first_parent) is None:
        raise ValueError("child parent is missing")

    visited: set[str] = set()
    current_key = child_key
    current_payload: Mapping[str, Any] = payload
    current_ref = child_ref
    root_state: SourceState | None = None
    root_key: str | None = None
    root_refs: list[SourceState] = []

    while True:
        if current_key in visited or len(visited) >= 16:
            raise ValueError("child ancestry is cyclic or too deep")
        visited.add(current_key)
        parent_key = current_payload.get("parent_key")
        if not isinstance(parent_key, str) or not parent_key:
            raise ValueError("child parent reference is missing")
        parent_session = session_snapshot_for(parent_key)
        if parent_session is None:
            raise ValueError("child parent is missing")
        recorded_incarnation = current_payload.get("parent_incarnation")
        if (
            not isinstance(recorded_incarnation, str)
            or not recorded_incarnation
            or recorded_incarnation != parent_session.incarnation
        ):
            raise ValueError("child parent lifetime changed")

        parent_ref = _source_state_reference(
            current_payload.get("parent_source_state"),
            key=parent_key,
        )
        if parent_ref is not None:
            parent_snapshot = snapshot_for(parent_key)
            if not _source_snapshot_matches(parent_snapshot, parent_ref):
                raise ValueError("child parent source lifetime changed")
        elif current_ref is not None:
            raise ValueError("canonical child has no parent source reference")

        current_root_key = current_payload.get("root_key")
        if current_root_key is not None and (
            not isinstance(current_root_key, str) or not current_root_key
        ):
            raise ValueError("child root reference is malformed")
        root_ref_raw = current_payload.get("root_source_state")
        if root_ref_raw is not None:
            if not isinstance(current_root_key, str):
                raise ValueError("child root source has no root key")
            root_ref = _source_state_reference(root_ref_raw, key=current_root_key)
            if root_ref is None:
                raise ValueError("child root source reference is malformed")
            root_snapshot = snapshot_for(current_root_key)
            if not _source_snapshot_matches(root_snapshot, root_ref):
                raise ValueError("child root source lifetime changed")
            root_refs.append(root_ref)

        if parent_key.startswith("delegated:"):
            parent_metadata = session_manager.read_session_metadata(parent_key)
            metadata_value = (
                parent_metadata.get("metadata")
                if isinstance(parent_metadata, dict) else None
            )
            parent_metadata_dict = (
                cast(dict[str, Any], metadata_value)
                if isinstance(metadata_value, dict) else None
            )
            parent_payload_value = (
                parent_metadata_dict.get("delegation_child")
                if parent_metadata_dict is not None else None
            )
            if not isinstance(parent_payload_value, dict):
                raise ValueError("child ancestry metadata is missing")
            parent_payload = cast(dict[str, Any], parent_payload_value)
            if parent_ref is not None:
                ancestor_ref = _source_state_reference(
                    parent_payload.get("source_state"),
                    key=parent_key,
                )
                if ancestor_ref is not None and not ancestor_ref.same_origin(parent_ref):
                    raise ValueError("child ancestry source reference conflicts")
            current_key = parent_key
            current_payload = parent_payload
            current_ref = _source_state_reference(
                parent_payload.get("source_state"),
                key=parent_key,
            )
            if current_ref is not None:
                parent_snapshot = snapshot_for(parent_key)
                if not _source_snapshot_matches(parent_snapshot, current_ref):
                    raise ValueError("child ancestor source lifetime changed")
            continue

        if not _is_websocket_channel_session_key(parent_key):
            raise ValueError("child ancestry does not terminate at a WebSocket root")
        root_key = parent_key
        if current_root_key is not None and current_root_key != root_key:
            raise ValueError("child root ancestry changed")
        break

    assert root_key is not None
    if parent_ref_for_child is not None and first_parent == root_key:
        root_refs.append(parent_ref_for_child)
    if root_refs:
        root_state = root_refs[0]
        if any(not root_state.same_origin(item) for item in root_refs[1:]):
            raise ValueError("child root source references conflict")
    if child_ref is not None and (
        parent_ref_for_child is None
        or (root_key != first_parent and root_state is None)
    ):
        raise ValueError("canonical child ancestry is incomplete")
    return _ChildAncestry(
        parent_key=first_parent,
        root_key=root_key,
        child_snapshot=child_snapshot,
        child_state=child_ref,
        parent_state=parent_ref_for_child,
        root_state=root_state,
    )


def _origin_digest(state: SourceState) -> str:
    raw = "\0".join((
        state.store_identity,
        state.session_key,
        state.incarnation,
        str(state.generation),
    ))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _session_lifetime_digest(
    key: str,
    incarnation: str,
    generation: int,
    store_identity: str = "",
) -> str:
    raw = "\0".join((store_identity, key, incarnation, str(generation)))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _encode_child_cursor(kind: str, *, anchor: str, **bindings: str) -> str:
    payload = {"v": 1, "kind": kind, "anchor": anchor, **bindings}
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(encoded).decode("ascii").rstrip("=")


def _decode_child_cursor(value: str, *, kind: str) -> dict[str, object] | None:
    if not value or len(value) > 2048:
        return None
    try:
        padded = value + "=" * (-len(value) % 4)
        decoded: object = json.loads(
            base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        )
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(decoded, dict):
        return None
    # JSON decoding returns a built-in dictionary. Keep values untrusted and
    # validate each key before exposing a string-keyed internal view.
    raw_fields = cast(dict[object, object], decoded)
    fields: dict[str, object] = {}
    for raw_key, raw_value in raw_fields.items():
        if not isinstance(raw_key, str):
            return None
        fields[raw_key] = raw_value
    version = fields.get("v")
    cursor_kind = fields.get("kind")
    anchor = fields.get("anchor")
    if (
        type(version) is not int
        or version != 1
        or not isinstance(cursor_kind, str)
        or cursor_kind != kind
        or not isinstance(anchor, str)
        or not anchor
    ):
        return None
    return fields


def _hydrated_child_payload(
    child_key: str,
    payload: Mapping[str, Any],
    *,
    parent_key: str,
    root_key: str,
    parent_source: SourceState | None,
    root_source: SourceState | None,
    child_source: SourceState | None,
    runtime_executable: bool,
) -> dict[str, Any] | None:
    child_id = payload.get("child_id")
    profile = payload.get("profile")
    state = payload.get("state")
    generation = payload.get("runtime_generation", 0 if child_source is not None else None)
    if (
        not isinstance(child_id, str)
        or not child_id
        or not isinstance(profile, str)
        or not profile
        or not isinstance(state, str)
        or not state
        or (generation is None and child_source is not None)
        or (generation is not None and (type(generation) is not int or generation < 0))
    ):
        return None
    run_sequence_value: object = payload.get("run_sequence")
    state_sequence_value: object = payload.get("state_sequence")
    control_epoch_value: object = payload.get("control_epoch")
    run_sequence = (
        run_sequence_value
        if type(run_sequence_value) is int and run_sequence_value >= 0
        else 0
    )
    state_sequence = (
        state_sequence_value
        if type(state_sequence_value) is int and state_sequence_value >= 0
        else 0
    )
    control_epoch = (
        control_epoch_value
        if type(control_epoch_value) is int and control_epoch_value >= 0
        else 0
    )
    child: dict[str, Any] = {
        "history_kind": "canonical" if child_source is not None else "summary",
        "parent_session_key": parent_key,
        "child_id": child_id,
        "child_session_key": child_key,
        "profile": profile,
        **({"harness": payload["harness"]} if is_external_harness(payload.get("harness")) else {}),
        **delegated_child_display_fields(payload),
        "state": state,
        "runtime_generation": generation,
        "task_label": payload.get("task_label") if isinstance(payload.get("task_label"), str) else None,
        "task_label_truncated": payload.get("task_label_truncated") is True,
        "result_summary": payload.get("result_summary") if isinstance(payload.get("result_summary"), str) else None,
        "result_summary_truncated": payload.get("result_summary_truncated") is True,
        "outcome": payload.get("outcome") if isinstance(payload.get("outcome"), str) else None,
        "parent_run_id": payload.get("attempt_id") if isinstance(payload.get("attempt_id"), str) else None,
        "spawn_call_id": payload.get("spawn_call_id") if isinstance(payload.get("spawn_call_id"), str) else None,
        "child_run_id": payload.get("current_run_id") if isinstance(payload.get("current_run_id"), str) else None,
        "root_key": root_key,
        "run_sequence": run_sequence,
        "state_sequence": state_sequence,
        "control_epoch": control_epoch,
        "pending_approval_id": payload.get("pending_approval_id") if isinstance(payload.get("pending_approval_id"), str) else None,
        "blocked_run_id": payload.get("blocked_run_id") if isinstance(payload.get("blocked_run_id"), str) else None,
        "result_disposition": None,
        "holds_capacity": payload.get("holds_capacity") if type(payload.get("holds_capacity")) is bool else None,
    }
    if state in DELEGATED_CHILD_RUN_TOTAL_STATES:
        for name in DELEGATED_CHILD_RUN_TOTAL_FIELDS:
            if (total := delegated_child_run_total(payload.get(name))) is not None:
                child[name] = total
    updated_at: object = payload.get("updated_at")
    created_at: object = payload.get("created_at")
    child["created_at"] = (
        float(created_at)
        if isinstance(created_at, (int, float)) and not isinstance(created_at, bool)
        else 0.0
    )
    child["updated_at"] = (
        float(updated_at)
        if isinstance(updated_at, (int, float)) and not isinstance(updated_at, bool)
        else None
    )
    child["owned_work"] = child["holds_capacity"] is True
    if child_source is None:
        for name in ("runtime_generation", "run_sequence", "state_sequence", "control_epoch"):
            value = payload.get(name)
            child[name] = value if type(value) is int and value >= 0 else None
    child["can_stop"] = bool(
        child_source is not None
        and runtime_executable
        and state in {"reserved", "active", "joining", "waiting_approval"}
        and child["holds_capacity"] is not False
    )
    for name, source in (
        ("parent", parent_source),
        ("root", root_source),
        ("child", child_source),
    ):
        child[f"{name}_store_identity"] = source.store_identity if source is not None else None
        child[f"{name}_incarnation"] = source.incarnation if source is not None else None
        child[f"{name}_generation"] = source.generation if source is not None else None
    result = payload.get("background_result")
    if isinstance(result, dict):
        disposition = cast(dict[str, Any], result).get("state")
        if isinstance(disposition, str) and disposition:
            child["result_disposition"] = disposition
    return child


def _source_origin_payload(state: SourceState | None) -> dict[str, Any] | None:
    if state is None:
        return None
    return {
        "store_identity": state.store_identity,
        "session_key": state.session_key,
        "incarnation": state.incarnation,
        "generation": state.generation,
    }


def _canonical_child_display_text(value: object) -> str:
    """Project structured source content to readable text without Python reprs."""
    from kohaku.utils.helpers import stringify_text_blocks

    if isinstance(value, str):
        return value
    if isinstance(value, list):
        text_blocks = stringify_text_blocks(cast(list[object], value))
        if text_blocks is not None:
            return text_blocks
        parts: list[str] = []
        for item in cast(list[object], value):
            if isinstance(item, Mapping):
                block = cast(Mapping[str, Any], item)
                kind = block.get("type")
                if kind in {"image", "image_url"}:
                    parts.append("[image]")
                    continue
                if kind in {"input_audio", "audio", "audio_url"}:
                    parts.append("[audio]")
                    continue
                text = next(
                    (
                        block.get(name)
                        for name in ("text", "output_text", "transcript", "content")
                        if isinstance(block.get(name), str)
                    ),
                    None,
                )
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(part for part in parts if part)
    if isinstance(value, Mapping):
        data = cast(Mapping[str, Any], value)
        for name in ("text", "output_text", "transcript", "content"):
            text = data.get(name)
            if isinstance(text, str):
                return text
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            return ""
    return "" if value is None else str(value)


def _canonical_child_tool_events(event: Mapping[str, Any]) -> list[dict[str, Any]]:
    role = event.get("role")
    if role == "assistant":
        calls = event.get("tool_calls")
        if not isinstance(calls, list):
            return []
        tool_events: list[dict[str, Any]] = []
        for raw_call in cast(list[object], calls):
            if not isinstance(raw_call, Mapping):
                continue
            call = cast(Mapping[str, Any], raw_call)
            function = call.get("function")
            if not isinstance(function, Mapping):
                continue
            function_data = cast(Mapping[str, Any], function)
            call_id = call.get("id")
            name = function_data.get("name")
            if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
                continue
            arguments = function_data.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except (TypeError, ValueError):
                    pass
            tool_events.append({
                "phase": "start",
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
            })
        return tool_events
    if role == "tool":
        call_id = event.get("tool_call_id")
        name = event.get("name")
        if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
            return []
        status = event.get("_outcome_status")
        phase = "end" if status in {None, "", "ok", "success"} else "error"
        tool_event: dict[str, Any] = {
            "phase": phase,
            "call_id": call_id,
            "name": name,
            "result": event.get("content"),
        }
        if phase == "error":
            tool_event["error"] = event.get("content")
        return [tool_event]
    return []


def _child_history_response(
    handler: GatewayHTTPHandler,
    child_key: str,
    payload: Mapping[str, Any],
    ancestry: _ChildAncestry,
    *,
    limit: int,
    before: str | None,
    scope: WorkspaceScope,
    allow_folder_grants: bool,
    include_workspace_scope: bool,
) -> Response:
    snapshot = ancestry.child_snapshot
    is_canonical = snapshot is not None
    if is_canonical:
        child_state = ancestry.child_state
        parent_state = ancestry.parent_state
        root_state = ancestry.root_state
        if child_state is None or parent_state is None or root_state is None:
            return _http_error(404, "session not found")
        child_binding = _origin_digest(child_state)
        parent_binding = _origin_digest(parent_state)
        root_binding = _origin_digest(root_state)
        visible_events = _canonical_child_visible_events(snapshot)
        tool_calls = _canonical_child_tool_calls(visible_events)
        overview = _child_overview_fields(payload, [event for _index, event in visible_events])
        page_end = len(visible_events)
        if before:
            cursor = _decode_child_cursor(before, kind="child_history")
            if cursor is None:
                return _http_error(400, "invalid child history cursor")
            if (
                cursor.get("child") != child_binding
                or cursor.get("parent") != parent_binding
                or cursor.get("root") != root_binding
            ):
                return _http_error(409, "child_history_cursor_stale")
            anchor_index = next(
                (
                    index
                    for index, (_event_index, event) in enumerate(visible_events)
                    if event.get("_event_id") == cursor["anchor"]
                ),
                None,
            )
            if anchor_index is None:
                return _http_error(409, "child_history_cursor_stale")
            page_end = anchor_index

        effective_limit = limit
        while True:
            page_start = max(0, page_end - effective_limit)
            selected = _canonical_child_rows(
                handler,
                visible_events[page_start:page_end],
                scope=scope,
                allow_folder_grants=allow_folder_grants,
                tool_calls=tool_calls,
            )
            has_more = page_start > 0
            cursor_value = (
                _encode_child_cursor(
                    "child_history",
                    anchor=str(selected[0]["id"]),
                    child=child_binding,
                    parent=parent_binding,
                    root=root_binding,
                )
                if has_more and selected else None
            )
            data: dict[str, Any] = {
                "schemaVersion": WEBUI_TRANSCRIPT_SCHEMA_VERSION,
                "sessionKey": child_key,
                "messages": selected,
                "completed_turn_ids": [],
                "has_pending_tool_calls": False,
                "active_turn_id": None,
                "read_only": True,
                "history_kind": "canonical",
                **({"harness": payload["harness"]} if is_external_harness(payload.get("harness")) else {}),
                "parent_session_key": ancestry.parent_key,
                "root_key": ancestry.root_key,
                "source": _source_origin_payload(child_state),
                **overview,
                "page": {
                    "before_cursor": cursor_value,
                    "has_more_before": has_more,
                    "loaded_message_count": len(selected),
                },
            }
            if include_workspace_scope:
                data["workspace_scope"] = handler.workspaces.scope_payload(scope)
            else:
                data["view"] = "history"
            response_size = len(json.dumps(data, ensure_ascii=False).encode("utf-8"))
            if response_size <= THREAD_PROJECTION_BUDGET_BYTES:
                return _http_json_response(data)
            if effective_limit <= 1:
                return _http_error(413, "child_history_record_too_large")
            effective_limit = max(1, effective_limit // 2)

    legacy_messages: list[dict[str, Any]] = []
    legacy_records: list[Mapping[str, Any]] = []
    raw_messages = payload.get("transcript")
    if not isinstance(raw_messages, list) and handler.session_manager is not None:
        session_data = handler.session_manager.read_session_file(child_key)
        raw_messages = session_data.get("messages") if isinstance(session_data, dict) else None
    if isinstance(raw_messages, list):
        for index, raw in enumerate(cast(list[object], raw_messages)):
            if not isinstance(raw, Mapping):
                continue
            message = cast(Mapping[str, Any], raw)
            role = message.get("role")
            if role not in {"user", "assistant"}:
                continue
            legacy_records.append(message)
            text = _canonical_child_display_text(message.get("content"))
            row: dict[str, Any] = {
                "id": f"delegated-summary-{index}",
                "role": role,
                "content": text,
                **_child_timestamp_fields(message),
            }
            legacy_messages.append(row)
    selected_summary = legacy_messages[-min(limit, 2):]
    summary_data: dict[str, Any] = {
        "schemaVersion": WEBUI_TRANSCRIPT_SCHEMA_VERSION,
        "sessionKey": child_key,
        "messages": selected_summary,
        "completed_turn_ids": [],
        "has_pending_tool_calls": False,
        "active_turn_id": None,
        "read_only": True,
        "history_kind": "summary",
        **({"harness": payload["harness"]} if is_external_harness(payload.get("harness")) else {}),
        "parent_session_key": ancestry.parent_key,
        "root_key": ancestry.root_key,
        "source": None,
        **_child_overview_fields(payload, legacy_records),
        "page": {
            "before_cursor": None,
            "has_more_before": False,
            "loaded_message_count": len(selected_summary),
        },
    }
    if include_workspace_scope:
        summary_data["workspace_scope"] = handler.workspaces.scope_payload(scope)
    else:
        summary_data["view"] = "history"
    if len(json.dumps(summary_data, ensure_ascii=False).encode("utf-8")) > THREAD_PROJECTION_BUDGET_BYTES:
        return _http_error(413, "child_history_record_too_large")
    return _http_json_response(summary_data)


def _child_timestamp_fields(event: Mapping[str, Any]) -> dict[str, object]:
    """Expose persisted event time without manufacturing a history timestamp."""
    milliseconds: object = event.get("created_at_ms")
    if (
        isinstance(milliseconds, (int, float))
        and not isinstance(milliseconds, bool)
        and 0 <= milliseconds < 10_000_000_000_000_000
    ):
        return {"createdAt": int(milliseconds), "timestampAvailable": True}
    timestamp = event.get("timestamp")
    if isinstance(timestamp, str):
        from datetime import datetime

        try:
            converted = datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp() * 1000
            return {"createdAt": int(max(0, converted)), "timestampAvailable": True}
        except (ValueError, OverflowError, OSError):
            pass
    return {"createdAt": 0, "timestampAvailable": False}


def _canonical_child_rows(
    handler: GatewayHTTPHandler,
    selected_events: list[tuple[int, dict[str, Any]]],
    *,
    scope: WorkspaceScope,
    allow_folder_grants: bool,
    tool_calls: Mapping[int, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    from kohaku.attachments.context import media_paths_for_message
    from kohaku.runtime_context import public_history_message
    from kohaku.session.history_visibility import is_hidden_history_message

    rows: list[dict[str, Any]] = []
    for index, event in selected_events:
        role = event.get("role")
        if role not in {"user", "assistant", "tool"} or is_hidden_history_message(event):
            continue
        public = public_history_message(event)
        content_value = public.get("content")
        content = _canonical_child_display_text(content_value)
        media_paths = media_paths_for_message(event)
        media = handler.media.augment_transcript_media(
            media_paths,
            allow_folder_grants=allow_folder_grants,
        ) if media_paths else []
        if role == "assistant":
            content = handler.media.rewrite_local_markdown_images(
                content,
                workspace_path=scope.project_path,
                allow_folder_grants=allow_folder_grants,
                publication=False,
            )
        event_id = event.get("_event_id")
        if not isinstance(event_id, str) or not event_id:
            raise ValueError("canonical child event has no stable identity")
        row: dict[str, Any] = {
            "id": event_id,
            "role": role,
            "content": content,
            **_child_timestamp_fields(event),
        }
        run_id = event.get("_run_id")
        if isinstance(run_id, str) and run_id:
            row["turnId"] = run_id
        if media:
            row["media"] = media
        tool_events = _canonical_child_tool_events(public)
        if tool_events:
            row["toolEvents"] = tool_events
        if role == "tool":
            row["kind"] = "trace"
            row.update(_child_tool_trace_fields(tool_events, tool_calls.get(index)))
        rows.append(row)
    return rows


def _canonical_child_tool_calls(
    visible_events: Sequence[tuple[int, Mapping[str, Any]]],
) -> dict[int, Mapping[str, Any]]:
    """Pair each tool result with the assistant call it answers, across page edges."""
    from kohaku.runtime_context import public_history_message

    open_calls: dict[str, Mapping[str, Any]] = {}
    matched: dict[int, Mapping[str, Any]] = {}
    for index, event in visible_events:
        role = event.get("role")
        if role == "assistant":
            for call in _canonical_child_tool_events(public_history_message(event)):
                open_calls[call["call_id"]] = call
        elif role == "tool":
            call_id = event.get("tool_call_id")
            if isinstance(call_id, str) and call_id in open_calls:
                matched[index] = open_calls[call_id]
    return matched


def _child_tool_trace_fields(
    result_events: Sequence[Mapping[str, Any]],
    call: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Describe one tool result with the parent transcript's activity projection.

    The line names the call and its arguments. The output stays in the tool
    event as result detail and is never the row's text.
    """
    events: list[dict[str, Any]] = []
    for result_event in result_events:
        event = dict(result_event)
        if call is not None:
            arguments: object = call.get("arguments")
            # Unparsed arguments are shown verbatim; keep the trace on one line.
            if isinstance(arguments, str) and "\n" in arguments:
                arguments = json.dumps(arguments, ensure_ascii=False)
            event["arguments"] = arguments
        events.append(event)
    projected = replay_transcript_to_ui_messages(
        [{"event": "message", "kind": "tool_hint", "tool_events": events}]
    )
    if not projected:
        return {"content": ""}
    return {name: projected[0][name] for name in ("content", "traces", "toolEvents")}


def _child_overview_fields(
    payload: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
) -> dict[str, object]:
    """Facts about the whole child that every history page carries."""
    from kohaku.runtime_context import public_history_message

    fields: dict[str, object] = {}
    assignment: object = payload.get("assignment")
    if not isinstance(assignment, str) or not assignment.strip():
        first_request = next((event for event in events if event.get("role") == "user"), None)
        assignment = (
            _canonical_child_display_text(public_history_message(first_request).get("content"))
            if first_request is not None
            else ""
        )
    if assignment.strip():
        fields["assignment"] = assignment[:_CHILD_ASSIGNMENT_MAX_CHARS]
    fields.update(delegated_child_display_fields(payload))
    duration_ms = _child_duration_ms(payload, events)
    if duration_ms is not None:
        fields["duration_ms"] = duration_ms
    return fields


def _child_duration_ms(
    payload: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
) -> int | None:
    """Time from the first to the last record of a finished child, when known."""
    if payload.get("state") not in _CHILD_FINISHED_STATES:
        return None
    if events:
        first = _child_timestamp_fields(events[0])
        last = _child_timestamp_fields(events[-1])
        if first["timestampAvailable"] and last["timestampAvailable"]:
            elapsed = cast(int, last["createdAt"]) - cast(int, first["createdAt"])
            return elapsed if elapsed >= 0 else None
    # Source events need not carry times; the child record spans the same run.
    # Settling a delivered background result moves updated_at past that run.
    delivery = payload.get("background_result")
    if isinstance(delivery, dict) and cast(dict[str, Any], delivery).get("state") != "pending":
        return None
    created_at: object = payload.get("created_at")
    updated_at: object = payload.get("updated_at")
    if (
        not isinstance(created_at, (int, float))
        or not isinstance(updated_at, (int, float))
        or not 0 < created_at <= updated_at
    ):
        return None
    return round((updated_at - created_at) * 1000)


def _canonical_child_visible_events(
    snapshot: SourceSnapshot,
) -> list[tuple[int, dict[str, Any]]]:
    from kohaku.session.history_visibility import is_hidden_history_message

    return [
        (index, event)
        for index, event in enumerate(snapshot.events)
        if event.get("role") in {"user", "assistant", "tool"}
        and not is_hidden_history_message(event)
    ]


def _payload_source_state(payload: Mapping[str, Any], name: str) -> dict[str, Any] | None:
    value = payload.get(name)
    if not isinstance(value, dict):
        return None
    state = cast(dict[str, Any], value)
    if not all(
        isinstance(state.get(field), str) and state.get(field)
        for field in ("store_identity", "session_key", "incarnation")
    ) or type(state.get("generation")) is not int:
        return None
    return state


def _source_state_is_current(
    session_manager: SessionManager,
    key: str,
    expected: Mapping[str, Any],
) -> bool:
    backend = session_manager.source_backend(key)
    if backend is None:
        return False
    try:
        state = backend.source.load_source_snapshot(key).state
    except Exception:
        return False
    return (
        state.store_identity == expected.get("store_identity")
        and state.session_key == expected.get("session_key")
        and state.incarnation == expected.get("incarnation")
        and state.generation == expected.get("generation")
    )


def load_canonical_child_messages(
    session_manager: SessionManager,
    child_key: str,
    payload: Mapping[str, Any],
) -> list[dict[str, Any]] | None:
    """Read canonical child history, or return None for summary-only children."""
    expected = _payload_source_state(payload, "source_state")
    if expected is None:
        return None
    if not _source_state_is_current(session_manager, child_key, expected):
        raise ValueError("child source lifetime changed")
    backend = session_manager.source_backend(child_key)
    if backend is None:
        raise ValueError("child source is unavailable")
    snapshot = backend.source.load_source_snapshot(child_key)
    messages: list[dict[str, Any]] = []
    for event in snapshot.events:
        role = event.get("role")
        content = event.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        messages.append({"role": role, "content": content})
    return messages


def resolve_child_root_key(
    session_manager: SessionManager,
    child_key: str,
) -> str | None:
    """Resolve a child key to its direct WebSocket root with incarnation checks."""
    current = child_key
    seen: set[str] = set()
    while current.startswith("delegated:"):
        if current in seen:
            return None
        seen.add(current)
        child_metadata = session_manager.read_session_metadata(current)
        metadata_value = child_metadata.get("metadata") if isinstance(child_metadata, dict) else None
        metadata = cast(dict[str, Any], metadata_value) if isinstance(metadata_value, dict) else None
        payload_value = metadata.get("delegation_child") if metadata is not None else None
        payload = cast(dict[str, Any], payload_value) if isinstance(payload_value, dict) else None
        if payload is None:
            return None
        parent_key = payload.get("parent_key")
        if not isinstance(parent_key, str) or not parent_key:
            return None
        parent_snapshot = session_manager.read_session_snapshot(parent_key)
        if parent_snapshot is None:
            return None
        recorded = payload.get("parent_incarnation")
        if isinstance(recorded, str) and recorded and recorded != parent_snapshot.incarnation:
            return None
        current = parent_key
    if not _is_websocket_channel_session_key(current):
        return None
    return current


def _is_websocket_channel_session_key(key: str) -> bool:
    return is_webui_session_key(key)
