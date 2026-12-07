"""Permission-v2 routes keep the existing local authenticated mutation boundary."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from websockets.datastructures import Headers
from websockets.http11 import Request

from kohaku.agent.tools import native_process
from kohaku.security import native_admission
from kohaku.security.desktop_permissions import WorkspacePermissionConflictError
from kohaku.security.folder_grants import FolderGrantStore
from kohaku.security.workspace_access import default_workspace_scope
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.manager import Session, SessionManager, SessionWriteConflict
from kohaku.session.pending_followups import PendingFollowupRecord
from kohaku.session.runtime_authority import DurableSessionAuthority
from kohaku.session.source_store import SourceSessionStore
from kohaku.session.webui_turns import (
    clear_websocket_turn_if_current,
    register_queued_websocket_turn_if_idle,
)
from kohaku.session.workspace_access_recovery import (
    WorkspaceAccessActionError,
    WorkspaceAccessRecoveryOwner,
)
from kohaku.webui import ws_http
from kohaku.webui.inbound_commands import WebUICommandRouter
from kohaku.webui.transcript import write_session_messages_as_transcript
from kohaku.webui.workspaces import WebUIWorkspaceController, WorkspacePermissionActionError
from kohaku.webui.ws_http import WEBSOCKET_MUTATION_ROUTES, GatewayHTTPHandler
from tests.webui.test_child_thread_route import _make_channel


@pytest.mark.parametrize(("action", "path"), [
    ("workspace.access.allow_once", "/api/workspaces/access/allow-once"),
    ("workspace.access.mode.set", "/api/workspaces/access/mode"),
    ("workspace.access.prepare_full", "/api/workspaces/access/prepare-full"),
])
def test_permission_v2_actions_have_frozen_local_mutation_routes(action: str, path: str) -> None:
    assert WEBSOCKET_MUTATION_ROUTES[action] == path


def test_prepare_full_fails_closed_for_unknown_or_unmanaged_draft(
    tmp_path: Path,
) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    sessions = SessionManager(home, sessions_root=tmp_path / "sessions")
    controller = WebUIWorkspaceController(
        session_manager=sessions,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=FolderGrantStore(
            agent_home=home,
            instance_root=instance,
            path=instance / "webui" / "folder-grants.json",
        ),
        native_supervisor_available=True,
    )
    chat = str(uuid.uuid4())

    with pytest.raises(WorkspacePermissionActionError) as local_only:
        controller.prepare_full({"chat_id": chat}, local_ui=False)
    assert local_only.value.status == 403

    with pytest.raises(WorkspacePermissionActionError) as unknown:
        controller.prepare_full({"chat_id": chat}, local_ui=False, owner_authorized=True)
    assert unknown.value.status == 404
    with pytest.raises(WorkspacePermissionActionError) as local_unknown:
        controller.prepare_full({"chat_id": chat}, local_ui=True)
    assert local_unknown.value.status == 404

    controller.stage_scope(chat, default_workspace_scope(project, True))
    with pytest.raises(WorkspacePermissionActionError) as unmanaged:
        controller.prepare_full({"chat_id": chat}, local_ui=True)
    assert unmanaged.value.status == 503


def test_real_ordinary_chat_permission_projection_has_no_recovery_record(
    tmp_path: Path,
) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    sessions = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:ordinary-chat"
    session = Session(key, metadata={
        "webui": True,
        "workspace_scope": default_workspace_scope(project, True).metadata(),
    })
    sessions._jsonl_store.save(session)
    sessions._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    controller = WebUIWorkspaceController(
        session_manager=sessions,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=FolderGrantStore(
            agent_home=home,
            instance_root=instance,
            path=instance / "webui" / "folder-grants.json",
        ),
        native_supervisor_available=True,
    )
    recovery = WorkspaceAccessRecoveryOwner(sessions, controller)

    projection = recovery.workspace_permissions("ordinary-chat", controls_available=True)

    assert projection["mode"] == "restricted"
    assert projection["state"] == "active"
    assert projection["task_access"] is None
    assert projection["retirement"] is None


def test_reset_rejects_old_restricted_confirmation_before_granting_full(
    tmp_path: Path,
) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    sessions = SessionManager(home, sessions_root=tmp_path / "sessions")
    chat_id = "reset-old-confirmation"
    key = f"websocket:{chat_id}"
    session = Session(
        key,
        metadata={
            "webui": True,
            "workspace_scope": default_workspace_scope(project, True).metadata(),
        },
    )
    sessions._jsonl_store.save(session)
    sessions._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    controller = WebUIWorkspaceController(
        session_manager=sessions,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=FolderGrantStore(
            agent_home=home,
            instance_root=instance,
            path=instance / "webui" / "folder-grants.json",
        ),
        native_supervisor_available=True,
    )
    old_source = controller._source_binding(key)
    assert old_source is not None
    old_projection = controller._permission_projection(
        key,
        old_source,
        can_enable_full=True,
        unavailable_reason=None,
    )

    assert sessions.reset_session(key) is not None
    replacement_source = controller._source_binding(key)
    assert replacement_source is not None and replacement_source != old_source
    assert controller.ingress_full_reference(chat_id, local_ui=True) is None

    with pytest.raises(WorkspacePermissionActionError, match="permission_changed"):
        controller.set_permission_mode({
            "chat_id": chat_id,
            "mode": "full",
            "expected_runtime_id": old_projection["runtime_id"],
            "expected_permission_revision": old_projection["revision"],
        }, local_ui=True)
    assert controller.ingress_full_reference(chat_id, local_ui=True) is None

    current = controller._permission_projection(
        key,
        replacement_source,
        can_enable_full=True,
        unavailable_reason=None,
    )
    enabled = controller.set_permission_mode({
        "chat_id": chat_id,
        "mode": "full",
        "expected_runtime_id": current["runtime_id"],
        "expected_permission_revision": current["revision"],
    }, local_ui=True)
    assert enabled["workspace_permissions"]["mode"] == "full"


def test_delete_recreate_rejects_confirmation_from_previous_incarnation(
    tmp_path: Path,
) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    sessions = SessionManager(home, sessions_root=tmp_path / "sessions")
    chat_id = "recreate-old-confirmation"
    key = f"websocket:{chat_id}"

    def create_canonical_session() -> None:
        session = Session(
            key,
            metadata={
                "webui": True,
                "workspace_scope": default_workspace_scope(project, True).metadata(),
            },
        )
        sessions._jsonl_store.save(session)
        sessions._jsonl_store.source.upgrade_source_session(
            key,
            expected_revision=session.revision,
            expected_generation=session.generation,
            expected_incarnation=session.incarnation,
        )

    create_canonical_session()
    controller = WebUIWorkspaceController(
        session_manager=sessions,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=FolderGrantStore(
            agent_home=home,
            instance_root=instance,
            path=instance / "webui" / "folder-grants.json",
        ),
        native_supervisor_available=True,
    )
    owner = sessions.desktop_permissions
    old_source = controller._source_binding(key)
    assert old_source is not None
    old_projection = controller._permission_projection(
        key,
        old_source,
        can_enable_full=True,
        unavailable_reason=None,
    )

    assert sessions.delete_session(key)
    create_canonical_session()
    replacement_source = controller._source_binding(key)
    assert replacement_source is not None and replacement_source != old_source
    with pytest.raises(WorkspacePermissionActionError, match="permission_changed"):
        controller.set_permission_mode({
            "chat_id": chat_id,
            "mode": "full",
            "expected_runtime_id": old_projection["runtime_id"],
            "expected_permission_revision": old_projection["revision"],
        }, local_ui=True)
    assert owner.full_reference(
        session_key=key,
        source_binding=replacement_source,
    ) is None
    current = controller._permission_projection(
        key,
        replacement_source,
        can_enable_full=True,
        unavailable_reason=None,
    )
    enabled = controller.set_permission_mode({
        "chat_id": chat_id,
        "mode": "full",
        "expected_runtime_id": current["runtime_id"],
        "expected_permission_revision": current["revision"],
    }, local_ui=True)
    assert enabled["workspace_permissions"]["mode"] == "full"


def test_real_ordinary_owning_thread_read_projects_permissions_without_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    sessions = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:ordinary-owning-read"
    session = Session(
        key,
        metadata={
            "webui": True,
            "workspace_scope": default_workspace_scope(project, True).metadata(),
        },
    )
    sessions._jsonl_store.save(session)
    sessions._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    workspaces = WebUIWorkspaceController(
        session_manager=sessions,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=FolderGrantStore(
            agent_home=home,
            instance_root=instance,
            path=instance / "webui" / "folder-grants.json",
        ),
        native_supervisor_available=True,
    )
    recovery = WorkspaceAccessRecoveryOwner(sessions, workspaces)

    handler = object.__new__(GatewayHTTPHandler)
    handler.stop_target_for_key = None
    handler.config = SimpleNamespace(host="127.0.0.1")
    handler.workspace_controls_available = lambda _connection: True
    handler.check_api_token = lambda _request: True
    handler.session_manager = sessions
    handler.workspaces = workspaces
    handler.workspace_access_recovery = recovery
    handler.media = SimpleNamespace(
        augment_transcript_media=lambda paths, **_kwargs: paths,
        rewrite_local_markdown_images=lambda text, **_kwargs: text,
    )
    handler._log = SimpleNamespace(exception=lambda *_args: None)
    monkeypatch.setattr(ws_http, "build_webui_thread_response", lambda *_args, **_kwargs: {
        "chat_id": "ordinary-owning-read",
        "messages": [],
    })

    request = Request(
        "/api/webui/threads/websocket:ordinary-owning-read",
        Headers([("Host", "127.0.0.1:8765")]),
    )
    connection = SimpleNamespace(
        remote_address=("127.0.0.1", 1234),
        request=SimpleNamespace(headers=request.headers),
    )

    response = handler._handle_webui_thread_get(
        request,
        key,
        connection=connection,
    )

    assert response.status_code == 200, (response.status_code, response.body)
    body = json.loads(response.body)
    assert body["workspace_access_request"] is None
    assert body["workspace_permissions"]["mode"] == "restricted"
    assert body["workspace_permissions"]["state"] == "active"
    assert body["workspace_permissions"]["task_access"] is None


def test_old_generation_once_residual_projects_without_current_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Policy-only reservation: keep host identity deterministic without /proc.
    monkeypatch.setattr(
        native_admission,
        "current_host_identity",
        lambda: native_admission.HostIdentity("host-a", "boot-a", 101),
    )
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    sessions = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:old-once-residual"
    session = Session(key, metadata={"webui": True})
    sessions._jsonl_store.save(session)
    sessions._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    grants = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    controller = WebUIWorkspaceController(
        session_manager=sessions,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants,
        native_supervisor_available=True,
    )
    owner = sessions.desktop_permissions
    backend = sessions.source_backend(key)
    assert backend is not None
    initial = backend.source.load_source_snapshot(key)
    old_source = {
        "store_identity": initial.state.store_identity,
        "incarnation": initial.state.incarnation,
        "generation": initial.state.generation,
    }
    reference = owner.activate_once(
        session_key=key,
        source_binding=old_source,
        task_turn_id="old-turn",
        task_input_event_id="0" * 32,
        path=project,
        file_access="read_only",
        commands=False,
    )
    reservation = grants.view.try_begin_owned_native_process(owner, reference)
    assert reservation is not None

    # Model a source generation change while an old owner-tagged native tree is
    # still in the durable ledger. The new source has no matching Once marker.
    backend.source.reset_source_session(key, initial.state, [])
    owner.restart()
    recovery = WorkspaceAccessRecoveryOwner(sessions, controller)
    try:
        projection = recovery.workspace_permissions("old-once-residual", controls_available=True)
        assert projection["mode"] == "restricted"
        assert projection["state"] == "retiring"
        assert projection["task_access"] is None
        assert projection["retirement"]["reason"] == "restart"
        assert projection["retirement"]["active_processes"] == 1
        assert projection["retirement"]["unknown_processes"] == 0
    finally:
        assert reservation.cancel_if_unlaunched()


@pytest.mark.parametrize("status", ["cancelled", "invalidated"])
def test_terminal_once_request_keeps_duration_and_expired_state(
    tmp_path: Path,
    status: str,
) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    sessions = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = f"websocket:terminal-once-{status}"
    chat_id = key.removeprefix("websocket:")
    session = Session(
        key,
        messages=[{"role": "user", "content": "Read the selected project"}],
        metadata={
            "webui": True,
            "workspace_scope": default_workspace_scope(home, True).metadata(),
        },
    )
    sessions._jsonl_store.save(session)
    sessions._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    backend = sessions.source_backend(key)
    assert backend is not None
    snapshot = backend.source.load_source_snapshot(key)
    task_input = next(event for event in snapshot.events if event.get("role") == "user")
    binding = {
        "store_identity": snapshot.state.store_identity,
        "incarnation": snapshot.state.incarnation,
        "generation": snapshot.state.generation,
    }
    owner = sessions.desktop_permissions
    task_input_event_id = task_input["_event_id"]
    record: dict[str, Any] = {
        "version": 1,
        "access_request_id": "a" * 32,
        "revision": 2,
        "task": {"turn_id": "terminal-once-turn"},
        "blocked_turn_id": "terminal-once-turn",
        "tool_call_id": None,
        "created_at_ms": 1,
        "status": status,
        "reason": "folder_selection_required",
        "operation": "locate",
        "target": {"kind": "unknown", "path": None},
        "purpose": "Locate the requested project",
        "selected_path": str(project),
        "continuation_turn_id": None,
        "source_binding": binding,
        "task_input_event_id": task_input_event_id,
        "latest_input_event_id": task_input_event_id,
        "blocked_run_id": "b" * 32,
        "expected_scope": {"project_path": str(home), "access_mode": "restricted"},
        "resolved_grants_revision": 0,
        "selection_authority": {
            "kind": "once",
            "runtime_id": owner.runtime_id,
            "authority_epoch": 1,
        },
    }
    backend.source.commit_workspace_access_request(
        key,
        expected_binding=binding,
        expected_record=None,
        replacement_record=record,
        expected_latest_input_event_id=task_input_event_id,
    )
    controller = WebUIWorkspaceController(
        session_manager=sessions,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=FolderGrantStore(
            agent_home=home,
            instance_root=instance,
            path=instance / "webui" / "folder-grants.json",
        ),
        native_supervisor_available=True,
    )
    request = WorkspaceAccessRecoveryOwner(sessions, controller).get(chat_id)
    assert request is not None
    assert request["status"] == status
    assert request["selected_duration"] == "once"
    assert request["task_access_state"] == "expired"


def test_allow_once_expands_home_input_and_preserves_receipt_spelling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "agent"
    selected = home / "subdir"
    instance = tmp_path / "instance"
    selected.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    sessions = SessionManager(home, sessions_root=tmp_path / "sessions")
    chat_id = "once-tilde-receipt"
    key = f"websocket:{chat_id}"
    session = Session(
        key,
        messages=[{"role": "user", "content": "Read the selected folder"}],
        metadata={
            "webui": True,
            "workspace_scope": default_workspace_scope(home, True).metadata(),
        },
    )
    sessions._jsonl_store.save(session)
    sessions._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    backend = sessions.source_backend(key)
    assert backend is not None
    snapshot = backend.source.load_source_snapshot(key)
    task_input = next(event for event in snapshot.events if event.get("role") == "user")
    task_input_event_id = task_input["_event_id"]
    binding = {
        "store_identity": snapshot.state.store_identity,
        "incarnation": snapshot.state.incarnation,
        "generation": snapshot.state.generation,
    }
    request_record: dict[str, Any] = {
        "version": 1,
        "access_request_id": "e" * 32,
        "revision": 1,
        "task": {"turn_id": "once-tilde-turn"},
        "blocked_turn_id": "once-tilde-turn",
        "tool_call_id": None,
        "created_at_ms": 1,
        "status": "pending",
        "reason": "folder_selection_required",
        "operation": "read",
        "target": {"kind": "unknown", "path": None},
        "purpose": "Read the selected folder",
        "selected_path": None,
        "continuation_turn_id": None,
        "source_binding": binding,
        "task_input_event_id": task_input_event_id,
        "latest_input_event_id": task_input_event_id,
        "blocked_run_id": "f" * 32,
        "expected_scope": {"project_path": str(home), "access_mode": "restricted"},
        "resolved_grants_revision": None,
    }
    backend.source.commit_workspace_access_request(
        key,
        expected_binding=binding,
        expected_record=None,
        replacement_record=request_record,
        expected_latest_input_event_id=task_input_event_id,
    )
    grants = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    controller = WebUIWorkspaceController(
        session_manager=sessions,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants,
        native_supervisor_available=True,
    )
    permission_owner = sessions.desktop_permissions

    result = WorkspaceAccessRecoveryOwner(sessions, controller).allow_once({
        "chat_id": chat_id,
        "access_request_id": request_record["access_request_id"],
        "expected_revision": request_record["revision"],
        "path": "~/subdir",
        "file_access": "read_only",
        "commands": False,
        "expected_grants_revision": grants.snapshot().revision,
        "expected_runtime_id": permission_owner.runtime_id,
        "expected_permission_revision": permission_owner.revision,
    })

    assert result["once_receipt"]["submitted_path"] == "~/subdir"
    assert result["once_receipt"]["canonical_path"] == str(selected.resolve())
    assert result["once_receipt"]["file_access"] == "read_only"
    assert result["once_receipt"]["commands"] is False
    assert result["workspace_access_request"]["selected_path"] == str(selected.resolve())
    assert result["workspace_scope"]["project_path"] == str(home.resolve())
    assert grants.snapshot().grants == ()


def test_allow_once_does_not_reauthorize_while_prior_once_tree_is_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No process is launched; the reservation represents an active policy owner.
    monkeypatch.setattr(
        native_admission,
        "current_host_identity",
        lambda: native_admission.HostIdentity("host-a", "boot-a", 101),
    )
    home = tmp_path / "agent"
    old_project = tmp_path / "old-project"
    selected_project = tmp_path / "selected-project"
    instance = tmp_path / "instance"
    for directory in (home, old_project, selected_project):
        directory.mkdir()
    sessions = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:once-retirement-action"
    chat_id = "once-retirement-action"
    session = Session(
        key,
        messages=[{"role": "user", "content": "Read the selected project"}],
        metadata={
            "webui": True,
            "workspace_scope": default_workspace_scope(home, True).metadata(),
        },
    )
    sessions._jsonl_store.save(session)
    sessions._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    backend = sessions.source_backend(key)
    assert backend is not None
    snapshot = backend.source.load_source_snapshot(key)
    task_input = next(event for event in snapshot.events if event.get("role") == "user")
    binding = {
        "store_identity": snapshot.state.store_identity,
        "incarnation": snapshot.state.incarnation,
        "generation": snapshot.state.generation,
    }
    turn_id = "once-retirement-turn"
    task_input_event_id = task_input["_event_id"]
    record: dict[str, Any] = {
        "version": 1,
        "access_request_id": "c" * 32,
        "revision": 1,
        "task": {"turn_id": turn_id},
        "blocked_turn_id": turn_id,
        "tool_call_id": None,
        "created_at_ms": 1,
        "status": "pending",
        "reason": "folder_selection_required",
        "operation": "locate",
        "target": {"kind": "unknown", "path": None},
        "purpose": "Locate the requested project",
        "selected_path": None,
        "continuation_turn_id": None,
        "source_binding": binding,
        "task_input_event_id": task_input_event_id,
        "latest_input_event_id": task_input_event_id,
        "blocked_run_id": "d" * 32,
        "expected_scope": {"project_path": str(home), "access_mode": "restricted"},
        "resolved_grants_revision": None,
    }
    backend.source.commit_workspace_access_request(
        key,
        expected_binding=binding,
        expected_record=None,
        replacement_record=record,
        expected_latest_input_event_id=task_input_event_id,
    )
    grants = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    controller = WebUIWorkspaceController(
        session_manager=sessions,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants,
        native_supervisor_available=True,
    )
    owner = sessions.desktop_permissions
    reference = owner.activate_once(
        session_key=key,
        source_binding=binding,
        task_turn_id=turn_id,
        task_input_event_id=task_input_event_id,
        path=old_project,
        file_access="read_only",
        commands=False,
    )
    owner_tag = owner.native_owner_tag(reference)
    assert owner_tag is not None
    reservation = grants.view.try_begin_owned_native_process(owner, reference)
    assert reservation is not None
    owner.retire_once(
        session_key=key,
        source_binding=binding,
        task_turn_id=turn_id,
        task_input_event_id=task_input_event_id,
        reason="task_cancelled",
        active_turn=False,
        active_processes=0,
        unknown_processes=0,
        process_counts=lambda: grants.view.tagged_native_process_counts(owner_tag),
    )
    recovery = WorkspaceAccessRecoveryOwner(sessions, controller)
    try:
        with pytest.raises(WorkspaceAccessActionError) as rejected:
            recovery.allow_once({
                "chat_id": chat_id,
                "access_request_id": record["access_request_id"],
                "expected_revision": record["revision"],
                "path": str(selected_project),
                "file_access": "read_only",
                "commands": False,
                "expected_grants_revision": controller.grant_snapshot().revision,
                "expected_runtime_id": owner.runtime_id,
                "expected_permission_revision": owner.revision,
            })
        assert rejected.value.status == 409
        assert str(rejected.value) == "native_processes_active"
        latest = backend.source.load_source_snapshot(key)
        assert latest.header["metadata"]["workspace_access_request"] == record
        projection = owner.projection(
            session_key=key,
            source_binding=binding,
            task_turn_id=turn_id,
            task_input_event_id=task_input_event_id,
        )
        assert projection["task_access"]["state"] == "retiring"
        assert projection["retirement"]["active_processes"] == 1
    finally:
        assert reservation.cancel_if_unlaunched()


@pytest.mark.asyncio
async def test_real_mode_conflict_is_serialized_and_cached_as_typed_websocket_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exercise wire serialization and permission state without a native child.
    monkeypatch.setattr(native_process, "native_supervisor_available", lambda: True)
    monkeypatch.setattr(
        native_admission,
        "current_host_identity",
        lambda: native_admission.HostIdentity("host-a", "boot-a", 101),
    )
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    sessions = SessionManager(home, sessions_root=tmp_path / "sessions")
    chat_id = "mode-frame"
    key = f"websocket:{chat_id}"
    session = Session(
        key,
        messages=[{"role": "user", "content": "Read the project"}],
        metadata={
            "webui": True,
            "workspace_scope": default_workspace_scope(project, True).metadata(),
        },
    )
    sessions._jsonl_store.save(session)
    sessions._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    grants = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    controller = WebUIWorkspaceController(
        session_manager=sessions,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants,
        native_supervisor_available=True,
    )
    owner = sessions.desktop_permissions
    source = controller._source_binding(key)
    assert source is not None
    initial = owner.projection(session_key=key, source_binding=source)
    enabled = controller.set_permission_mode({
        "chat_id": chat_id,
        "mode": "full",
        "expected_runtime_id": owner.runtime_id,
        "expected_permission_revision": initial["revision"],
    }, local_ui=True)
    assert enabled["workspace_permissions"]["mode"] == "full"
    reference = owner.full_reference(session_key=key, source_binding=source)
    assert reference is not None
    backend = sessions.source_backend(key)
    assert backend is not None
    source_snapshot = backend.source.load_source_snapshot(key)
    user_event = next(event for event in source_snapshot.events if event.get("role") == "user")
    task_event_id = user_event["_event_id"]
    current_scope = controller.scope_for_session_key(key)
    recovery_record = {
        "version": 1,
        "access_request_id": "e" * 32,
        "revision": 1,
        "task": {"turn_id": "retiring-turn"},
        "blocked_turn_id": "retiring-turn",
        "tool_call_id": None,
        "created_at_ms": 1,
        "status": "pending",
        "reason": "folder_selection_required",
        "operation": "locate",
        "target": {"kind": "unknown", "path": None},
        "purpose": "Locate the requested project",
        "selected_path": None,
        "continuation_turn_id": None,
        "source_binding": source,
        "task_input_event_id": task_event_id,
        "latest_input_event_id": task_event_id,
        "blocked_run_id": "f" * 32,
        "expected_scope": {
            "project_path": str(current_scope.project_path),
            "access_mode": current_scope.access_mode,
        },
        "resolved_grants_revision": None,
    }
    backend.source.commit_workspace_access_request(
        key,
        expected_binding=source,
        expected_record=None,
        replacement_record=recovery_record,
        expected_latest_input_event_id=task_event_id,
    )
    recovery = WorkspaceAccessRecoveryOwner(sessions, controller)
    owner_tag = owner.native_owner_tag(reference)
    assert owner_tag is not None
    reservation = grants.view.try_begin_owned_native_process(owner, reference)
    assert reservation is not None
    closed: list[bool] = []
    assert owner.register_native_stdin(
        reference,
        object(),
        lambda: closed.append(True) or True,
        lambda: grants.view.tagged_native_process_counts(owner_tag),
    )

    class Connection:
        remote_address = ("127.0.0.1", 1234)
        request = SimpleNamespace(headers=Headers([("Host", "127.0.0.1:8765")]))

    connection = Connection()
    connections = {connection}
    frames: list[dict[str, Any]] = []
    dispatches = 0

    async def send(_connection, event: str, **payload: Any) -> None:
        frames.append({"event": event, **payload})

    async def publish_event(*_args: object, **_kwargs: object) -> None:
        return None

    handler = object.__new__(GatewayHTTPHandler)
    handler.config = SimpleNamespace(host="127.0.0.1")
    handler.check_api_token = lambda _request: True
    handler.authorize_webui_mutation = lambda *_args: None
    handler.session_manager = sessions
    handler.workspaces = controller
    handler.bus = SimpleNamespace(publish_event=publish_event)
    handler._log = SimpleNamespace(exception=lambda *_args: None)

    async def dispatch(_connection, request, path):
        nonlocal dispatches
        dispatches += 1
        return await handler._handle_workspace_permission_action(
            _connection, request, path,
        )

    handler._dispatch_resolved = dispatch
    router = WebUICommandRouter(
        SimpleNamespace(webui_send_event=send),
        SimpleNamespace(
            http=handler,
            endpoint=SimpleNamespace(webui_connections=connections),
            media=None,
            ingress=None,
            transcripts=None,
            workspaces=controller,
            temporary_chats=None,
            session_projection=None,
            session_manager=sessions,
        ),
    )
    current = controller._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )
    envelope = {
        "request_id": "full-conflict-frame",
        "action": "workspace.access.mode.set",
        "payload": {
            "chat_id": chat_id,
            "mode": "restricted",
            "expected_runtime_id": owner.runtime_id,
            "expected_permission_revision": current["revision"],
        },
    }
    turn_owner = register_queued_websocket_turn_if_idle(chat_id, "retiring-turn")
    assert turn_owner is not None
    async with acquire_execution(
        sessions._jsonl_store,
        key,
        run_id="full-retirement-turn",
    ):
        await router.start_webui_request(connection, envelope)
        await asyncio.gather(*tuple(router.request_tasks.values()))
    assert clear_websocket_turn_if_current(chat_id, turn_owner)
    first = frames[-1]
    assert first["error"]["workspace_permissions"]["retirement"] == {
        "reason": "mode_changed",
        "active_turn": True,
        "active_processes": 1,
        "unknown_processes": 0,
    }

    retained_projection = recovery.workspace_permissions(
        chat_id,
        controls_available=True,
    )
    assert retained_projection["retirement"] == {
        "reason": "mode_changed",
        "active_turn": False,
        "active_processes": 1,
        "unknown_processes": 0,
    }
    controller_projection = controller._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )
    assert retained_projection["retirement"] == controller_projection["retirement"]

    assert reservation.cancel_if_unlaunched()
    quiescent = recovery.workspace_permissions(chat_id, controls_available=True)
    assert quiescent["mode"] == "full"
    assert quiescent["state"] == "retiring"
    assert quiescent["retirement"] == {
        "reason": "mode_changed",
        "active_turn": False,
        "active_processes": 0,
        "unknown_processes": 0,
    }
    assert not owner.authorizes_full(reference, session_key=key, source_binding=source)
    stable_revision = quiescent["revision"]
    assert recovery.workspace_permissions(chat_id, controls_available=True)["revision"] == stable_revision
    assert owner.revision == stable_revision

    await router.start_webui_request(connection, envelope)
    await asyncio.gather(*tuple(router.request_tasks.values()))
    replay = frames[-1]

    for frame in (first, replay):
        assert frame["event"] == "webui_response"
        assert frame["ok"] is False
        error = frame["error"]
        assert error["status"] == 409
        assert error["message"] == "native_processes_active"
        assert error["workspace_permissions"]["state"] == "retiring"
        assert error["workspace_permissions"]["retirement"]["active_processes"] == 1
        assert error["workspace_scope"]["effective_access"]["boundary"] == "folder"
        assert error["workspace_scope"]["effective_access"]["source"] != "full"
    assert replay == first
    assert dispatches == 1
    assert closed == [True]

    latest = controller._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )
    retry = {
        "request_id": "full-conflict-retry",
        "action": "workspace.access.mode.set",
        "payload": {
            "chat_id": chat_id,
            "mode": "restricted",
            "expected_runtime_id": owner.runtime_id,
            "expected_permission_revision": latest["revision"],
        },
    }
    await router.start_webui_request(connection, retry)
    await asyncio.gather(*tuple(router.request_tasks.values()))
    assert frames[-1]["ok"] is True
    assert frames[-1]["result"]["workspace_permissions"]["mode"] == "restricted"
    assert dispatches == 2


@pytest.mark.asyncio
async def test_full_retirement_activity_keeps_canonical_pending_followup_busy(
    tmp_path: Path,
) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    sessions = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:retirement-followup"
    session = Session(key, metadata={"webui": True})
    sessions._jsonl_store.save(session)
    sessions._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    backend = sessions.source_backend(key)
    assert backend is not None
    workspaces = WebUIWorkspaceController(
        session_manager=sessions,
        default_workspace=home,
        default_restrict_to_workspace=True,
        native_supervisor_available=True,
    )
    owner = sessions.desktop_permissions
    source = workspaces._source_binding(key)
    assert source is not None
    reference = owner.enable_full(
        session_key=key,
        source_binding=source,
        persistent=True,
        existing=True,
        local=True,
        idle=True,
        configured_sandbox=False,
        supervisor_available=True,
        stores_healthy=True,
    )
    with pytest.raises(WorkspacePermissionConflictError, match="chat_running"):
        owner.disable_full(
            session_key=key,
            source_binding=source,
            active_turn=True,
            active_processes=0,
            unknown_processes=0,
        )
    assert not owner.authorizes_full(reference, session_key=key, source_binding=source)

    followup = PendingFollowupRecord(
        identifier="a" * 32,
        sender_id="local-ui",
        chat_id="retirement-followup",
        content="Please also inspect the changelog",
        media=(),
        metadata={},
    )
    async with acquire_execution(backend, key, run_id="pending-followup") as execution:
        assert backend.source.admit_pending_followup(key, execution, followup)

    projection = workspaces._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )
    assert projection["state"] == "retiring"
    assert projection["retirement"]["active_turn"] is True


def test_full_retirement_activity_retains_busy_when_source_cannot_be_rechecked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    home.mkdir()
    project.mkdir()
    sessions = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:retirement-source-unavailable"
    session = Session(key, metadata={"webui": True})
    sessions._jsonl_store.save(session)
    sessions._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    workspaces = WebUIWorkspaceController(
        session_manager=sessions,
        default_workspace=home,
        default_restrict_to_workspace=True,
        native_supervisor_available=True,
    )
    owner = sessions.desktop_permissions
    source = workspaces._source_binding(key)
    assert source is not None
    reference = owner.enable_full(
        session_key=key,
        source_binding=source,
        persistent=True,
        existing=True,
        local=True,
        idle=True,
        configured_sandbox=False,
        supervisor_available=True,
        stores_healthy=True,
    )
    with pytest.raises(WorkspacePermissionConflictError, match="chat_running"):
        owner.disable_full(
            session_key=key,
            source_binding=source,
            active_turn=True,
            active_processes=0,
            unknown_processes=0,
        )
    assert not owner.authorizes_full(reference, session_key=key, source_binding=source)
    monkeypatch.setattr(workspaces, "_source_binding", lambda _key: None)

    projection = workspaces._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )

    assert projection["state"] == "retiring"
    assert projection["retirement"]["active_turn"] is True


@pytest.mark.parametrize("path", [
    "/api/workspaces/access/allow-once",
    "/api/workspaces/access/mode",
    "/api/workspaces/access/prepare-full",
])
@pytest.mark.asyncio
async def test_permission_v2_routes_reject_direct_http_writes(path: str) -> None:
    handler = object.__new__(GatewayHTTPHandler)
    handler.config = SimpleNamespace(trusted_proxy_auth=None, token_issue_path=None)
    handler.settings_routes = SimpleNamespace(is_mutation_path=lambda _path: False)
    handler._log = SimpleNamespace()
    handler._log_slow_http = lambda *_args: None
    response = await handler.dispatch(
        SimpleNamespace(remote_address=("127.0.0.1", 1234)),
        Request(path, Headers([("Host", "127.0.0.1:8765")])),
    )
    assert response.status_code == 405


@pytest.mark.asyncio
async def test_permission_projection_is_attached_only_to_local_owning_thread_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scope = SimpleNamespace(project_path="/tmp/project")
    permission_projection = {
        "version": 1,
        "mode": "restricted",
        "state": "active",
        "revision": 7,
    }

    class Recovery:
        def __init__(self) -> None:
            self.permission_calls: list[tuple[str, bool]] = []

        def thread_permission_context(
            self,
            chat_id: str,
            _snapshot: object,
            *,
            controls_available: bool,
            scope: object,
        ) -> tuple[dict[str, object], dict[str, object], None]:
            self.permission_calls.append((chat_id, controls_available))
            return {"chat_id": chat_id, "status": "ready"}, permission_projection, None

    recovery = Recovery()
    handler = object.__new__(GatewayHTTPHandler)
    handler.stop_target_for_key = None
    handler.config = SimpleNamespace(host="127.0.0.1")
    handler.workspace_controls_available = lambda _connection: True
    handler.check_api_token = lambda _request: True
    handler.session_manager = SimpleNamespace(
        read_existing_canonical_source=lambda _key: (object(), SimpleNamespace(header={"metadata": {}})),
        read_session_file=lambda _key: {"messages": []},
    )
    handler.workspaces = SimpleNamespace(
        scope_for_session_key=lambda _key, **_kwargs: scope,
        scope_payload=lambda _scope, **_kwargs: {"project_path": "/tmp/project"},
        folder_grants_allowed_for_session=lambda _key: False,
    )
    handler.workspace_access_recovery = recovery
    handler.media = SimpleNamespace(
        augment_transcript_media=lambda paths, **_kwargs: paths,
        rewrite_local_markdown_images=lambda text, **_kwargs: text,
    )
    handler._log = SimpleNamespace(exception=lambda *_args: None)
    monkeypatch.setattr(ws_http, "build_webui_thread_response", lambda *_args, **_kwargs: {
        "chat_id": "chat-a",
        "messages": [],
    })

    request = Request(
        "/api/webui/threads/websocket:chat-a",
        Headers([("Host", "127.0.0.1:8765")]),
    )
    local = SimpleNamespace(
        remote_address=("127.0.0.1", 1234),
        request=SimpleNamespace(headers=request.headers),
    )
    local_response = handler._handle_webui_thread_get(
        request,
        "websocket:chat-a",
        connection=local,
    )
    assert local_response.status_code == 200, (local_response.status_code, local_response.body)
    local_body = json.loads(local_response.body)
    assert local_body["workspace_permissions"] == permission_projection
    assert local_body["workspace_access_request"] == {"chat_id": "chat-a", "status": "ready"}
    assert recovery.permission_calls == [("chat-a", True)]

    remote = SimpleNamespace(
        remote_address=("203.0.113.1", 1234),
        request=SimpleNamespace(headers=request.headers),
    )
    remote_response = handler._handle_webui_thread_get(
        request,
        "websocket:chat-a",
        connection=remote,
    )
    remote_body = json.loads(remote_response.body)
    assert "workspace_permissions" not in remote_body
    assert "workspace_access_request" not in remote_body
    assert recovery.permission_calls == [("chat-a", True)]


@pytest.mark.asyncio
async def test_local_thread_request_permissions_and_scope_share_live_once_authority(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    sessions_root = tmp_path / "sessions"
    home.mkdir()
    project.mkdir()
    session_manager = SessionManager(home, sessions_root=sessions_root)
    key = "websocket:chat-once"
    scope = default_workspace_scope(project, True)
    session = Session(
        key,
        metadata={"webui": True, "workspace_scope": scope.metadata()},
    )
    backend = session_manager._jsonl_store
    backend.save(session)
    backend.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    workspaces = WebUIWorkspaceController(
        session_manager=session_manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=FolderGrantStore(
            agent_home=home,
            instance_root=instance,
            path=instance / "webui" / "folder-grants.json",
        ),
        native_supervisor_available=False,
    )
    owner = session_manager.desktop_permissions
    source = workspaces._source_binding(key)
    assert source is not None
    reference = owner.activate_once(
        session_key=key,
        source_binding=source,
        task_turn_id="turn-once",
        task_input_event_id="event-once",
        path=project,
        file_access="read_only",
        commands=False,
    )
    selected_access = workspaces.focus_owner.effective_access(
        project,
        permission_reference=reference,
    )
    permissions = owner.projection(
        session_key=key,
        source_binding=source,
        task_turn_id="turn-once",
        task_input_event_id="event-once",
    )

    class Recovery:
        def thread_permission_context(
            self,
            _chat_id: str,
            _snapshot: object,
            *,
            controls_available: bool,
            scope: object,
        ) -> tuple[dict[str, object], dict[str, object], object]:
            assert controls_available
            return (
                {"selected_access": selected_access, "task_access_state": "active"},
                permissions,
                reference,
            )

    handler = object.__new__(GatewayHTTPHandler)
    handler.stop_target_for_key = None
    handler.config = SimpleNamespace(host="127.0.0.1")
    handler.workspace_controls_available = lambda _connection: True
    handler.check_api_token = lambda _request: True
    session_manager.read_session_file = lambda _key: {"messages": []}
    handler.session_manager = session_manager
    handler.workspaces = workspaces
    handler.workspace_access_recovery = Recovery()
    handler.media = SimpleNamespace(
        augment_transcript_media=lambda paths, **_kwargs: paths,
        rewrite_local_markdown_images=lambda text, **_kwargs: text,
    )
    handler._log = SimpleNamespace(exception=lambda *_args: None)
    monkeypatch.setattr(ws_http, "build_webui_thread_response", lambda *_args, **_kwargs: {
        "chat_id": "chat-once",
        "messages": [],
    })

    request = Request(
        "/api/webui/threads/websocket:chat-once",
        Headers([("Host", "127.0.0.1:8765")]),
    )
    connection = SimpleNamespace(
        remote_address=("127.0.0.1", 1234),
        request=SimpleNamespace(headers=request.headers),
    )
    response = handler._handle_webui_thread_get(
        request,
        "websocket:chat-once",
        connection=connection,
    )
    assert response.status_code == 200
    body = json.loads(response.body)
    thread_access = body["workspace_scope"]["effective_access"]
    assert thread_access["source"] == "task"
    assert thread_access["read"] is True
    assert thread_access["write"] is False
    assert body["workspace_access_request"]["selected_access"] == thread_access
    assert body["workspace_permissions"]["task_access"]["state"] == "active"
    assert body["workspace_permissions"]["task_access"]["folders"] == [
        {"path": str(project.resolve()), "file_access": "read_only", "commands": False},
    ]


async def test_first_managed_chat_open_does_not_read_unrelated_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    lease = await DurableSessionAuthority(workspace, sessions_root=tmp_path / "sessions").acquire()
    try:
        manager = lease.manager
        key = "websocket:first-open"
        assert manager.upsert_session_metadata(key, {
            "webui": True,
            "workspace_scope": default_workspace_scope(workspace, True).metadata(),
        }, create_if_absent=True)
        write_session_messages_as_transcript(key, [
            {"role": "user", "content": "saved question"},
            {"role": "assistant", "content": "saved reply"},
        ])
        # A new journal entry also invalidates the mode-resolution cache.
        manager.admit_persistent_write("cli:unrelated")

        resolver = manager._mode_resolver
        assert resolver is not None
        read = resolver.storage.read
        load_snapshot = SourceSessionStore.load_source_snapshot
        source_reads: set[str] = set()
        snapshots: list[str] = []

        def observe_source_read(name: str, **kwargs: Any) -> bytes:
            if name.endswith(".jsonl") and "/" not in name:
                source_reads.add(name)
            return read(name, **kwargs)

        def observe_snapshot(store: SourceSessionStore, session_key: str, **kwargs: Any):
            snapshots.append(session_key)
            return load_snapshot(store, session_key, **kwargs)

        monkeypatch.setattr(resolver.storage, "read", observe_source_read)
        monkeypatch.setattr(SourceSessionStore, "load_source_snapshot", observe_snapshot)
        gateway = _make_channel(tmp_path, manager).gateway
        token = gateway.tokens.issue_api_token(300)
        headers = Headers([("Host", "127.0.0.1:8765"), ("Authorization", f"Bearer {token}")])
        connection = SimpleNamespace(
            remote_address=("127.0.0.1", 1234), request=SimpleNamespace(headers=headers),
        )
        path = "/api/sessions/websocket%3Afirst-open/webui-thread?limit=40&direction=latest"

        response = await gateway.http.dispatch(connection, Request(path, headers))

        assert response.status_code == 200
        body = json.loads(response.body)
        assert [row["content"] for row in body["messages"]] == ["saved question", "saved reply"]
        assert body["workspace_permissions"]["mode"] == "restricted"
        assert body["workspace_access_request"] is None
        assert source_reads == {f"{manager.storage_key(key)}.jsonl"}
        assert snapshots == [key]
    finally:
        assert lease.close is not None
        await lease.close()


@pytest.mark.parametrize("remote", [False, True])
async def test_saved_history_and_controls_have_independent_availability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remote: bool,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    lease = await DurableSessionAuthority(workspace, sessions_root=tmp_path / "sessions").acquire()
    key = "websocket:split-read"
    try:
        manager = lease.manager
        assert manager.upsert_session_metadata(key, {
            "webui": True,
            "workspace_scope": default_workspace_scope(workspace, True).metadata(),
        }, create_if_absent=True)
        history = [
            {"role": "user", "content": "saved question"},
            {"role": "assistant", "content": "saved reply"},
        ]
        write_session_messages_as_transcript(key, history)
        gateway = _make_channel(tmp_path, manager).gateway
        token = gateway.tokens.issue_api_token(300)
        headers = Headers([("Host", "127.0.0.1:8765"), ("Authorization", f"Bearer {token}")])
        connection = SimpleNamespace(
            remote_address=("127.0.0.1", 1234), request=SimpleNamespace(headers=headers),
        )

        async def read(query: str) -> tuple[int, dict[str, Any]]:
            if remote:
                return gateway.http.mobile_thread_payload(
                    key, {"view": [query]}, owner=True,
                )
            response = await gateway.http.dispatch(
                connection, Request(f"/api/sessions/{key}/webui-thread?view={query}", headers),
            )
            return response.status_code, json.loads(response.body) if response.status_code == 200 else {}

        def unavailable(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("live projection unavailable")

        def no_stop(*_args: object, **_kwargs: object) -> None:
            pytest.fail("a saved history read must not project Stop")

        recovery = gateway.http.workspace_access_recovery
        assert recovery is not None
        with monkeypatch.context() as patch:
            patch.setattr(recovery, "thread_permission_context", unavailable)
            status, body = await read("history")
            assert status == 200
            assert [row["content"] for row in body["messages"]] == ["saved question", "saved reply"]
            assert body["view"] == "history"
            assert "workspace_permissions" not in body
            assert "workspace_access_request" not in body
            assert "stop_target" not in body

            patch.setattr(gateway.http, "stop_target_for_key", no_stop)
            assert (await read("history"))[0] == 200

        def no_history(*_args: object, **_kwargs: object) -> None:
            pytest.fail("a controls read must not replay saved history")

        with monkeypatch.context() as patch:
            patch.setattr(ws_http, "build_webui_thread_response", no_history)
            status, body = await read("controls")
            assert status == 200
            assert body["view"] == "controls"
            assert body["workspace_permissions"]["mode"] == "restricted"
            assert body["workspace_access_request"] is None
            assert "messages" not in body
            patch.setattr(recovery, "thread_permission_context", unavailable)
            assert (await read("controls"))[0] == 503

        # A persisted Full label is folder context, not permission evidence.
        # Its owner need not answer for the saved conversation to be readable.
        assert manager.upsert_session_metadata(key, {
            "workspace_scope": default_workspace_scope(workspace, False).metadata(),
        })
        with monkeypatch.context() as patch:
            patch.setattr(manager.desktop_permissions, "full_reference", unavailable)
            assert (await read("history"))[0] == 200

        # Leave a readable display copy to prove it is not read authority.
        assert manager.delete_session(key)
        write_session_messages_as_transcript(key, history)
        assert (await read("history"))[0] == 404

        refused = await gateway.http.dispatch(
            connection, Request(f"/api/sessions/{key}/webui-thread?view=history", Headers()),
        )
        assert refused.status_code == 401
    finally:
        assert lease.close is not None
        await lease.close()


def test_restricted_mode_is_idempotent_while_once_is_live(tmp_path: Path) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    manager = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:mode-once"
    session = Session(key, metadata={"webui": True})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    grants = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    controller = WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants,
        native_supervisor_available=False,
    )
    source = controller._source_binding(key)
    assert source is not None
    owner = manager.desktop_permissions
    reference = owner.activate_once(
        session_key=key,
        source_binding=source,
        task_turn_id="turn-mode-once",
        task_input_event_id="event-mode-once",
        path=project,
        file_access="read_only",
        commands=False,
    )
    before = manager._jsonl_store.source.load_source_snapshot(key).state
    projection = owner.projection(session_key=key, source_binding=source)

    result = controller.set_permission_mode({
        "chat_id": "mode-once",
        "mode": "restricted",
        "expected_runtime_id": owner.runtime_id,
        "expected_permission_revision": projection["revision"],
    }, local_ui=True)

    after = manager._jsonl_store.source.load_source_snapshot(key).state
    assert owner.is_current_task_reference(reference)
    assert after == before
    assert result["workspace_permissions"]["task_access"] is None


def test_full_mode_action_projects_the_live_full_reference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from kohaku.agent.tools import native_process

    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    monkeypatch.setattr(native_process, "native_supervisor_available", lambda: True)
    manager = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:mode-full"
    scope = default_workspace_scope(project, True)
    session = Session(key, metadata={"webui": True, "workspace_scope": scope.metadata()})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    grants = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    controller = WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants,
        native_supervisor_available=True,
    )
    owner = manager.desktop_permissions
    source = controller._source_binding(key)
    assert source is not None
    current = controller._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )

    result = controller.set_permission_mode({
        "chat_id": "mode-full",
        "mode": "full",
        "expected_runtime_id": owner.runtime_id,
        "expected_permission_revision": current["revision"],
    }, local_ui=True)

    assert "error" not in result
    assert result["workspace_permissions"]["mode"] == "full"
    assert result["workspace_permissions"]["state"] == "active"
    assert result["workspace_scope"]["access_mode"] == "full"
    effective = result["workspace_scope"]["effective_access"]
    assert effective["source"] == "full"
    assert effective["boundary"] == "unrestricted"
    assert effective["read"] is True
    assert effective["write"] is True
    assert effective["commands"] == {
        "requested": True,
        "available": True,
        "backend": "native",
        "reason": None,
    }

    reference = owner.full_reference(session_key=key, source_binding=source)
    assert reference is not None
    reservation = grants.view.try_begin_owned_native_process(owner, reference)
    assert reservation is not None
    owner.restart()
    residual = controller._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )
    residual_scope = controller.scope_for_session_key(key)
    assert residual["mode"] == "full"
    assert residual["state"] == "retiring"
    assert residual_scope.access_mode == "full"
    future_access = controller.scope_payload(
        residual_scope,
        permission_retiring=True,
    )["effective_access"]
    assert future_access["source"] != "full"
    assert future_access["boundary"] == "folder"
    with pytest.raises(WorkspacePermissionActionError) as unavailable:
        controller.set_permission_mode({
            "chat_id": "mode-full",
            "mode": "full",
            "expected_runtime_id": owner.runtime_id,
            "expected_permission_revision": residual["revision"],
        }, local_ui=True)
    assert unavailable.value.message == "permission_retiring"


def test_reenabling_full_during_retirement_reports_permission_retiring(
    tmp_path: Path,
) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    manager = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:mode-retiring"
    session = Session(key, metadata={
        "webui": True,
        "workspace_scope": default_workspace_scope(project, True).metadata(),
    })
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    controller = WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=FolderGrantStore(
            agent_home=home,
            instance_root=instance,
            path=instance / "webui" / "folder-grants.json",
        ),
        native_supervisor_available=True,
    )
    owner = manager.desktop_permissions
    source = controller._source_binding(key)
    assert source is not None
    initial = owner.projection(session_key=key, source_binding=source)
    enabled = controller.set_permission_mode({
        "chat_id": "mode-retiring",
        "mode": "full",
        "expected_runtime_id": owner.runtime_id,
        "expected_permission_revision": initial["revision"],
    }, local_ui=True)
    reference = owner.full_reference(session_key=key, source_binding=source)
    assert reference is not None
    active = [1]
    assert owner.register_native_stdin(
        reference, object(), lambda: True, lambda: (active[0], 0),
    )

    retirement = controller.set_permission_mode({
        "chat_id": "mode-retiring",
        "mode": "restricted",
        "expected_runtime_id": owner.runtime_id,
        "expected_permission_revision": enabled["workspace_permissions"]["revision"],
    }, local_ui=True)
    assert retirement["error"] == {
        "status": 409,
        "message": "native_processes_active",
    }
    assert retirement["workspace_permissions"]["state"] == "retiring"
    assert retirement["workspace_scope"]["effective_access"]["source"] != "full"
    assert retirement["workspace_scope"]["effective_access"]["boundary"] == "folder"

    projection = retirement["workspace_permissions"]
    with pytest.raises(WorkspacePermissionActionError) as caught:
        controller.set_permission_mode({
            "chat_id": "mode-retiring",
            "mode": "full",
            "expected_runtime_id": owner.runtime_id,
            "expected_permission_revision": projection["revision"],
        }, local_ui=True)
    assert caught.value.status == 409
    assert caught.value.message == "permission_retiring"


def test_reset_and_delete_wait_for_full_native_tree_and_preserve_delete_observer(
    tmp_path: Path,
) -> None:
    home = tmp_path / "agent"
    instance = tmp_path / "instance"
    home.mkdir()
    manager = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:lifecycle"
    session = Session(key, metadata={"webui": True})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    grants = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants,
        native_supervisor_available=True,
    )
    source = manager.source_backend(key).source.load_source_snapshot(key).state
    binding = {
        "store_identity": source.store_identity,
        "incarnation": source.incarnation,
        "generation": source.generation,
    }
    owner = manager.desktop_permissions
    full = owner.enable_full(
        session_key=key,
        source_binding=binding,
        persistent=True,
        existing=True,
        local=True,
        idle=True,
        configured_sandbox=False,
        supervisor_available=True,
        stores_healthy=True,
    )
    active = [1]
    handle = object()
    assert owner.register_native_stdin(
        full, handle, lambda: True, lambda: (active[0], 0),
    )
    deleted: list[str] = []
    manager.set_delete_observer(deleted.append)

    with pytest.raises(SessionWriteConflict):
        manager.reset_session(key)
    retiring = owner.projection(session_key=key, source_binding=binding)
    assert retiring["mode"] == "full"
    assert retiring["state"] == "retiring"
    assert retiring["retirement"]["active_processes"] == 1
    assert manager._jsonl_store.source.load_source_snapshot(key).state.generation == source.generation

    active[0] = 0
    manager.reset_session(key)
    reset = manager._jsonl_store.source.load_source_snapshot(key)
    assert reset.state.generation == source.generation + 1
    assert owner.full_reference(session_key=key, source_binding=binding) is None
    assert deleted == []

    assert manager.delete_session(key)
    assert deleted == [key]


def test_remote_full_reference_is_bound_to_the_confirming_installation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from kohaku.agent.tools import native_process

    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    monkeypatch.setattr(native_process, "native_supervisor_available", lambda: True)
    manager = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:remote-full"
    scope = default_workspace_scope(project, True)
    session = Session(key, metadata={"webui": True, "workspace_scope": scope.metadata()})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    grants = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    controller = WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants,
        native_supervisor_available=True,
    )
    owner = manager.desktop_permissions
    source = controller._source_binding(key)
    assert source is not None
    current = controller._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )

    enabled = controller.set_permission_mode({
        "chat_id": "remote-full",
        "mode": "full",
        "expected_runtime_id": owner.runtime_id,
        "expected_permission_revision": current["revision"],
    }, local_ui=False, owner_authorized=True, owner_installation_id="install-phone")

    assert "error" not in enabled
    reference = controller.ingress_full_reference(
        "remote-full", local_ui=False, installation_id="install-phone",
    )
    assert reference is not None
    assert controller.ingress_full_reference(
        "remote-full", local_ui=False, installation_id="install-other",
    ) is None
    assert controller.ingress_full_reference(
        "remote-full", local_ui=False,
    ) is None
    assert controller.ingress_full_reference("remote-full", local_ui=True) is not None

    projection = owner.projection(session_key=key, source_binding=source)
    disabled = controller.set_permission_mode({
        "chat_id": "remote-full",
        "mode": "restricted",
        "expected_runtime_id": owner.runtime_id,
        "expected_permission_revision": projection["revision"],
    }, local_ui=True)
    assert "error" not in disabled
    assert controller.ingress_full_reference(
        "remote-full", local_ui=False, installation_id="install-phone",
    ) is None


def test_source_token_and_chat_request_defaults_are_versioned(tmp_path: Path) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    manager = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:defaults-chat"
    scope = default_workspace_scope(project, True)
    session = Session(key, metadata={"webui": True, "workspace_scope": scope.metadata()})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    controller = WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=FolderGrantStore(
            agent_home=home,
            instance_root=instance,
            path=instance / "webui" / "folder-grants.json",
        ),
    )

    token = controller.source_token("defaults-chat")
    assert isinstance(token, str) and len(token) == 32
    assert controller.remember_request_defaults("defaults-chat", scope) == 1
    assert controller.remember_request_defaults("defaults-chat", scope) == 2

    payload = manager.read_session_metadata(key)
    assert payload is not None
    defaults = payload["metadata"]["webui_request_defaults"]
    assert defaults["project_path"] == str(scope.project_path)
    assert defaults["access_mode"] == "restricted"
    assert defaults["revision"] == 2
    assert controller.source_token("defaults-chat") == token


def test_full_selected_during_a_running_turn_applies_to_the_next_request(
    tmp_path: Path,
) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    manager = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:mode-next"
    scope = default_workspace_scope(project, True)
    session = Session(key, metadata={"webui": True, "workspace_scope": scope.metadata()})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    grants = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    controller = WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants,
        native_supervisor_available=True,
    )
    owner = manager.desktop_permissions
    source = controller._source_binding(key)
    assert source is not None
    current = controller._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )
    turn_owner = register_queued_websocket_turn_if_idle("mode-next", "turn-1")
    assert turn_owner is not None
    try:
        result = controller.set_permission_mode({
            "chat_id": "mode-next",
            "mode": "full",
            "expected_runtime_id": owner.runtime_id,
            "expected_permission_revision": current["revision"],
        }, local_ui=True)

        assert "error" not in result
        assert result["workspace_permissions"]["mode"] == "full"
        assert result["workspace_scope"]["access_mode"] == "full"
        # The selected mode is current for the next request; the running turn
        # keeps its already-captured scope.
        assert controller.scope_for_session_key(key).access_mode == "full"

        next_scope = controller.scope_for_message(
            {},
            chat_id="mode-next",
            chat_running=True,
            controls_available=True,
        )
        assert next_scope.access_mode == "full"
        assert next_scope.project_path == project.resolve()
        reference = controller.ingress_full_reference(
            "mode-next",
            local_ui=True,
            request_turn_id="turn-next",
        )
        assert reference is not None
        assert controller.permission_owner.authorizes_full(
            reference,
            session_key=key,
            source_binding=source,
            request_turn_id="turn-next",
        )

        controller.mark_full_request_admitted("mode-next")
        controller.persist_scope("mode-next", next_scope)
        assert controller.scope_for_session_key(key).access_mode == "full"
    finally:
        clear_websocket_turn_if_current("mode-next", turn_owner)


def test_deferred_full_can_be_rolled_back_before_the_next_request(
    tmp_path: Path,
) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    manager = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:mode-next-rollback"
    scope = default_workspace_scope(project, True)
    session = Session(key, metadata={"webui": True, "workspace_scope": scope.metadata()})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    grants = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    controller = WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants,
        native_supervisor_available=True,
    )
    owner = manager.desktop_permissions
    source = controller._source_binding(key)
    assert source is not None
    current = controller._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )
    turn_owner = register_queued_websocket_turn_if_idle("mode-next-rollback", "turn-1")
    assert turn_owner is not None
    try:
        enabled = controller.set_permission_mode({
            "chat_id": "mode-next-rollback",
            "mode": "full",
            "expected_runtime_id": owner.runtime_id,
            "expected_permission_revision": current["revision"],
        }, local_ui=True)
        assert "error" not in enabled
        assert enabled["workspace_permissions"]["mode"] == "full"
        assert owner.full_reference(session_key=key, source_binding=source) is not None

        restricted = controller.set_permission_mode({
            "chat_id": "mode-next-rollback",
            "mode": "restricted",
            "expected_runtime_id": owner.runtime_id,
            "expected_permission_revision": enabled["workspace_permissions"]["revision"],
        }, local_ui=True)

        assert "error" not in restricted
        assert restricted["workspace_permissions"]["mode"] == "restricted"
        assert restricted["workspace_scope"]["access_mode"] == "restricted"
        assert owner.full_reference(session_key=key, source_binding=source) is None
    finally:
        clear_websocket_turn_if_current("mode-next-rollback", turn_owner)


def test_permission_control_v1_source_and_version_are_validated_before_effect(
    tmp_path: Path,
) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    manager = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:control-v1"
    scope = default_workspace_scope(project, True)
    session = Session(key, metadata={"webui": True, "workspace_scope": scope.metadata()})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    controller = WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=FolderGrantStore(
            agent_home=home,
            instance_root=instance,
            path=instance / "webui" / "folder-grants.json",
        ),
        native_supervisor_available=True,
    )
    owner = manager.desktop_permissions
    source = controller._source_binding(key)
    assert source is not None
    token = controller.source_token("control-v1")
    assert token is not None
    current = controller._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )
    base = {
        "chat_id": "control-v1",
        "mode": "restricted",
        "expected_runtime_id": owner.runtime_id,
        "expected_permission_revision": current["revision"],
    }

    for payload in (
        {**base, "request_settings_version": 1, "source_token": "tok-stale"},
        {**base, "request_settings_version": 1},
        {**base, "request_settings_version": 2, "source_token": token},
    ):
        with pytest.raises(WorkspacePermissionActionError) as rejected:
            controller.set_permission_mode(payload, local_ui=True)
        expected = (
            "update_required"
            if payload["request_settings_version"] == 2
            else "source_changed"
        )
        assert rejected.value.message == expected
    after = controller._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )
    assert after == current

    accepted = controller.set_permission_mode(
        {**base, "request_settings_version": 1, "source_token": token},
        local_ui=True,
    )
    assert "error" not in accepted

    prepared = controller.prepare_full(
        {
            "chat_id": "control-v1",
            "request_settings_version": 1,
            "source_token": token,
        },
        local_ui=True,
    )
    assert prepared["workspace_permissions"]["mode"] == "restricted"
    with pytest.raises(WorkspacePermissionActionError) as stale_prepare:
        controller.prepare_full(
            {
                "chat_id": "control-v1",
                "request_settings_version": 1,
                "source_token": "tok-stale",
            },
            local_ui=True,
        )
    assert stale_prepare.value.message == "source_changed"


def test_two_remote_installations_each_confirm_full_consent(tmp_path: Path) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    manager = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:two-owner"
    scope = default_workspace_scope(project, True)
    session = Session(key, metadata={"webui": True, "workspace_scope": scope.metadata()})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    controller = WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=FolderGrantStore(
            agent_home=home,
            instance_root=instance,
            path=instance / "webui" / "folder-grants.json",
        ),
        native_supervisor_available=True,
    )
    owner = manager.desktop_permissions
    source = controller._source_binding(key)
    assert source is not None
    token = controller.source_token("two-owner")
    assert token is not None
    current = controller._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )

    first = controller.set_permission_mode(
        {
            "chat_id": "two-owner",
            "mode": "full",
            "expected_runtime_id": owner.runtime_id,
            "expected_permission_revision": current["revision"],
        },
        local_ui=False,
        owner_authorized=True,
        owner_installation_id="install-a",
    )
    assert "error" not in first
    assert controller.ingress_full_reference(
        "two-owner",
        local_ui=False,
        installation_id="install-a",
        request_turn_id="turn-a",
    ) is not None
    assert controller.ingress_full_reference(
        "two-owner",
        local_ui=False,
        installation_id="install-b",
        request_turn_id="turn-b",
    ) is None

    second = controller.set_permission_mode(
        {
            "chat_id": "two-owner",
            "mode": "full",
            "expected_runtime_id": owner.runtime_id,
            "expected_permission_revision": first["workspace_permissions"]["revision"],
        },
        local_ui=False,
        owner_authorized=True,
        owner_installation_id="install-b",
    )
    assert "error" not in second
    assert controller.ingress_full_reference(
        "two-owner",
        local_ui=False,
        installation_id="install-b",
        request_turn_id="turn-b",
    ) is not None

    full_scope = controller.scope_from_envelope(
        {
            "workspace_scope": {
                "project_path": str(project),
                "access_mode": "full",
                "restrict_to_workspace": False,
            },
        },
        session_key=key,
        controls_available=True,
    )
    assert full_scope.access_mode == "full"

    owner.clear_remote_full_consents(installation_id="install-a")
    assert controller.ingress_full_reference(
        "two-owner",
        local_ui=False,
        installation_id="install-a",
    ) is None
    assert controller.ingress_full_reference(
        "two-owner",
        local_ui=False,
        installation_id="install-b",
        request_turn_id="turn-b",
    ) is not None

    owner.clear_remote_full_consents(session_key=key)
    assert controller.ingress_full_reference(
        "two-owner",
        local_ui=False,
        installation_id="install-b",
    ) is None


def test_v1_full_control_requires_a_bound_confirmation_id(tmp_path: Path) -> None:
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    manager = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:confirmation"
    scope = default_workspace_scope(project, True)
    session = Session(key, metadata={"webui": True, "workspace_scope": scope.metadata()})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    controller = WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=FolderGrantStore(
            agent_home=home,
            instance_root=instance,
            path=instance / "webui" / "folder-grants.json",
        ),
        native_supervisor_available=True,
    )
    owner = manager.desktop_permissions
    source = controller._source_binding(key)
    assert source is not None
    token = controller.source_token("confirmation")
    assert token is not None
    current = controller._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )
    prepared = controller.prepare_full(
        {
            "chat_id": "confirmation",
            "request_settings_version": 1,
            "source_token": token,
        },
        local_ui=True,
    )
    confirmation_id = prepared.get("full_confirmation_id")
    assert isinstance(confirmation_id, str) and confirmation_id
    payload = {
        "chat_id": "confirmation",
        "mode": "full",
        "expected_runtime_id": owner.runtime_id,
        "expected_permission_revision": current["revision"],
        "request_settings_version": 1,
        "source_token": token,
    }
    for invalid in (None, "wrong-id"):
        with pytest.raises(WorkspacePermissionActionError) as rejected:
            controller.set_permission_mode(
                {**payload, **({"full_confirmation_id": invalid} if invalid else {})},
                local_ui=True,
            )
        assert rejected.value.message == "confirmation_required"

    accepted = controller.set_permission_mode(
        {**payload, "full_confirmation_id": confirmation_id},
        local_ui=True,
    )
    assert "error" not in accepted
    assert accepted["workspace_permissions"]["mode"] == "full"


def test_steer_upgrades_active_run_permission_when_user_switched_to_full(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from kohaku.agent.loop import AgentLoop, RunTurnContext
    from kohaku.bus.events import InboundMessage
    from kohaku.security.desktop_permissions import attach_full_permission_to_message
    from kohaku.security.workspace_access import (
        bind_workspace_scope,
        build_workspace_scope,
        current_workspace_focus,
        reset_workspace_scope,
    )
    from kohaku.session.webui_turns import (
        upgrade_websocket_turn_scope_to_full,
        websocket_turn_scope,
    )
    from kohaku.webui.inbound_commands import steering_target_error

    home = tmp_path / "agent"
    project = tmp_path / "project"
    other_project = tmp_path / "other"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()
    other_project.mkdir()

    manager = SessionManager(home, sessions_root=tmp_path / "sessions")
    key = "websocket:steer-full-upgrade"
    restricted_scope = default_workspace_scope(project, True)
    session = Session(key, metadata={"webui": True, "workspace_scope": restricted_scope.metadata()})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    grants = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    controller = WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants,
        native_supervisor_available=True,
    )
    owner = manager.desktop_permissions
    source = controller._source_binding(key)
    assert source is not None
    current = controller._permission_projection(
        key,
        source,
        can_enable_full=True,
        unavailable_reason=None,
    )
    turn_owner = register_queued_websocket_turn_if_idle(
        "steer-full-upgrade",
        "turn-1",
        workspace_scope=restricted_scope.metadata(),
    )
    assert turn_owner is not None
    try:
        # 1. User switches permission mode to Full while turn-1 is running in restricted mode.
        enabled = controller.set_permission_mode(
            {
                "chat_id": "steer-full-upgrade",
                "mode": "full",
                "expected_runtime_id": owner.runtime_id,
                "expected_permission_revision": current["revision"],
            },
            local_ui=True,
        )
        assert "error" not in enabled
        assert enabled["workspace_permissions"]["mode"] == "full"

        # 2. Steer message receives the Full scope rather than being clamped to restricted.
        steer_envelope = {
            "request_intent": "steer",
            "target_turn_id": "turn-1",
            "content": "go ahead with full access",
        }
        steer_scope = controller.scope_for_message(
            steer_envelope,
            chat_id="steer-full-upgrade",
            chat_running=True,
            controls_available=True,
        )
        assert steer_scope.access_mode == "full"
        assert steer_scope.project_path == project.resolve()

        # 3. Same-project restricted -> full upgrade is accepted by steering_target_error,
        # while a different project_path is still rejected.
        assert (
            steering_target_error(
                steer_envelope,
                chat_id="steer-full-upgrade",
                scope=steer_scope,
            )
            is None
        )
        other_full_scope = build_workspace_scope(other_project, "full")
        assert steering_target_error(
            steer_envelope,
            chat_id="steer-full-upgrade",
            scope=other_full_scope,
        ) == ("not_admitted", "steering_context_changed")

        # 4. Mint Full reference, mark admitted, and upgrade the tracked active turn scope.
        full_ref = controller.ingress_full_reference(
            "steer-full-upgrade",
            local_ui=True,
            request_turn_id="turn-steer-1",
        )
        assert full_ref is not None
        controller.mark_full_request_admitted("steer-full-upgrade")
        assert upgrade_websocket_turn_scope_to_full("steer-full-upgrade", str(steer_scope.project_path))
        assert websocket_turn_scope("steer-full-upgrade") == steer_scope.metadata()

        # 5. Draining the steered message upgrades the active run's WorkspaceFocusCell & RunTurnContext.
        msg = InboundMessage(
            channel="websocket",
            sender_id="user",
            chat_id="steer-full-upgrade",
            content="go ahead with full access",
        )
        attach_full_permission_to_message(msg, full_ref)
        run_context = RunTurnContext(run_id="run-1")
        token = bind_workspace_scope(
            restricted_scope,
            permission_owner=owner,
            full_reference=None,
        )
        try:
            focus_before = current_workspace_focus()
            assert focus_before is not None
            assert focus_before.scope.access_mode == "restricted"
            assert focus_before.full_reference is None

            fake_loop = SimpleNamespace(sessions=manager)
            upgraded = AgentLoop._apply_steer_full_permission_upgrade(
                fake_loop,  # type: ignore[arg-type]
                msg,
                active_session_key=key,
                run_context=run_context,
            )
            assert upgraded is True
            focus_after = current_workspace_focus()
            assert focus_after is not None
            assert focus_after.scope.access_mode == "full"
            assert focus_after.scope.restrict_to_workspace is False
            assert focus_after.scope.project_path == project.resolve()
            assert focus_after.full_reference is full_ref
            assert run_context.workspace_full_reference is full_ref
        finally:
            reset_workspace_scope(token)
    finally:
        clear_websocket_turn_if_current("steer-full-upgrade", turn_owner)


def test_saved_full_permission_mode_persists_across_restart_and_clears_on_restricted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from kohaku.agent.tools import native_process
    from kohaku.security.desktop_permissions import (
        SESSION_PERMISSION_MODE_METADATA_KEY,
        persisted_permission_mode_from_metadata,
    )

    home = tmp_path / "agent"
    project_a = tmp_path / "project-a"
    project_b = tmp_path / "project-b"
    instance = tmp_path / "instance"
    sessions_root = tmp_path / "sessions"
    for directory in (home, project_a, project_b):
        directory.mkdir()
    monkeypatch.setattr(native_process, "native_supervisor_available", lambda: True)

    def _build_runtime(*, configured_exec_sandbox: bool = False):
        manager = SessionManager(home, sessions_root=sessions_root)
        grants = FolderGrantStore(
            agent_home=home,
            instance_root=instance,
            path=instance / "webui" / "folder-grants.json",
        )
        controller = WebUIWorkspaceController(
            session_manager=manager,
            default_workspace=home,
            default_restrict_to_workspace=True,
            grant_store=grants,
            configured_exec_sandbox=configured_exec_sandbox,
            native_supervisor_available=True,
        )
        return manager, controller

    manager1, controller1 = _build_runtime()
    key = "websocket:saved-full"
    scope = default_workspace_scope(project_a, True)
    session = Session(key, metadata={"webui": True, "workspace_scope": scope.metadata()})
    manager1._jsonl_store.save(session)
    manager1._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    owner1 = manager1.desktop_permissions
    source = controller1._source_binding(key)
    assert source is not None
    initial = controller1._permission_projection(
        key, source, can_enable_full=True, unavailable_reason=None,
    )

    enabled = controller1.set_permission_mode({
        "chat_id": "saved-full",
        "mode": "full",
        "expected_runtime_id": owner1.runtime_id,
        "expected_permission_revision": initial["revision"],
    }, local_ui=True)
    assert "error" not in enabled
    assert enabled["workspace_permissions"]["mode"] == "full"
    saved_meta = manager1.read_session_metadata(key)
    assert saved_meta is not None
    assert persisted_permission_mode_from_metadata(
        saved_meta["metadata"], expected_source=source,
    ) == "full"

    # Restart runtime (new SessionManager + DesktopPermissionOwner + controller).
    manager2, controller2 = _build_runtime()
    owner2 = manager2.desktop_permissions
    assert owner2.runtime_id != owner1.runtime_id
    source2 = controller2._source_binding(key)
    assert source2 == source

    projected = controller2._permission_projection(
        key, source2, can_enable_full=True, unavailable_reason=None,
    )
    assert projected["mode"] == "full"
    assert projected["state"] == "active"
    assert controller2.scope_for_session_key(key).access_mode == "full"
    assert controller2.ingress_full_reference("saved-full", local_ui=True) is not None
    # Remote devices still require explicit remote consent after restart.
    assert controller2.ingress_full_reference(
        "saved-full", local_ui=False, installation_id="install-phone",
    ) is None

    # Changing working folder while in restored Full mode preserves Full across another restart.
    moved_scope = controller2._scope_for_mode(project_b, "full")
    controller2.persist_scope("saved-full", moved_scope, create_if_absent=False)
    _manager3, controller3 = _build_runtime()
    restored_after_move = controller3.scope_for_session_key(key)
    assert restored_after_move.project_path == project_b.resolve()
    assert restored_after_move.access_mode == "full"

    # Configured exec sandbox prevents restoring Full after restart.
    _manager_sb, controller_sb = _build_runtime(configured_exec_sandbox=True)
    assert controller_sb.scope_for_session_key(key).access_mode == "restricted"
    sb_proj = controller_sb._permission_projection(
        key,
        source2,
        can_enable_full=False,
        unavailable_reason="configured_sandbox",
    )
    assert sb_proj["mode"] == "restricted"
    assert sb_proj["full_access_unavailable_reason"] == "configured_sandbox"

    # Switching back to restricted clears saved Full across future restarts.
    owner3 = _manager3.desktop_permissions
    proj3 = controller3._permission_projection(
        key, source2, can_enable_full=True, unavailable_reason=None,
    )
    disabled = controller3.set_permission_mode({
        "chat_id": "saved-full",
        "mode": "restricted",
        "expected_runtime_id": owner3.runtime_id,
        "expected_permission_revision": proj3["revision"],
    }, local_ui=True)
    assert "error" not in disabled
    assert disabled["workspace_permissions"]["mode"] == "restricted"
    meta_after_disable = _manager3.read_session_metadata(key)
    assert meta_after_disable is not None
    assert meta_after_disable["metadata"][SESSION_PERMISSION_MODE_METADATA_KEY]["mode"] == "restricted"

    _manager4, controller4 = _build_runtime()
    assert controller4.scope_for_session_key(key).access_mode == "restricted"
    assert controller4.ingress_full_reference("saved-full", local_ui=True) is None
    proj4 = controller4._permission_projection(
        key, source2, can_enable_full=True, unavailable_reason=None,
    )
    assert proj4["mode"] == "restricted"
    assert proj4["can_enable_full"] is True


def test_saved_full_permission_does_not_carry_across_session_reset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from kohaku.agent.tools import native_process

    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    sessions_root = tmp_path / "sessions"
    home.mkdir()
    project.mkdir()
    monkeypatch.setattr(native_process, "native_supervisor_available", lambda: True)

    manager = SessionManager(home, sessions_root=sessions_root)
    key = "websocket:reset-full"
    scope = default_workspace_scope(project, True)
    session = Session(key, metadata={"webui": True, "workspace_scope": scope.metadata()})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    grants = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    controller = WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants,
        native_supervisor_available=True,
    )
    owner = manager.desktop_permissions
    source = controller._source_binding(key)
    assert source is not None
    initial = controller._permission_projection(
        key, source, can_enable_full=True, unavailable_reason=None,
    )
    enabled = controller.set_permission_mode({
        "chat_id": "reset-full",
        "mode": "full",
        "expected_runtime_id": owner.runtime_id,
        "expected_permission_revision": initial["revision"],
    }, local_ui=True)
    assert "error" not in enabled

    # Resetting the session increments generation and invalidates the saved Full binding.
    assert manager.reset_session(key) is not None
    manager2 = SessionManager(home, sessions_root=sessions_root)
    grants2 = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    controller2 = WebUIWorkspaceController(
        session_manager=manager2,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants2,
        native_supervisor_available=True,
    )
    new_source = controller2._source_binding(key)
    assert new_source is not None
    assert new_source["generation"] == source["generation"] + 1
    assert controller2.scope_for_session_key(key).access_mode == "restricted"
    assert controller2.ingress_full_reference("reset-full", local_ui=True) is None
    proj = controller2._permission_projection(
        key, new_source, can_enable_full=True, unavailable_reason=None,
    )
    assert proj["mode"] == "restricted"


@pytest.mark.asyncio
async def test_steer_succeeds_after_mid_turn_select_workspace_and_clear(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Mid-turn select_workspace (and clear) must keep active-turn steer scopes synced."""
    import asyncio
    from functools import partial
    from types import SimpleNamespace

    from kohaku.agent.loop import AgentLoop
    from kohaku.agent.run_control import (
        ActiveRunHandle,
        SessionRunController,
        TaskRunControlAdapter,
    )
    from kohaku.agent.tools.context import (
        RequestContext,
        bind_request_context,
        reset_request_context,
    )
    from kohaku.agent.turn import TurnContext as RunTurnContext
    from kohaku.agent.turn import TurnRequest, TurnSource
    from kohaku.bus.events import InboundMessage
    from kohaku.context_repo.catalog import RepositoryCatalog
    from kohaku.context_repo.manager import ContextRepoManager
    from kohaku.context_repo.policy import ResourceAccessPolicy
    from kohaku.security.workspace_access import (
        WORKSPACE_SCOPE_METADATA_KEY,
        bind_workspace_scope,
        build_workspace_scope,
        reset_workspace_scope,
    )
    from kohaku.session.webui_turns import (
        clear_websocket_turn_if_current,
        register_queued_websocket_turn_if_idle,
        websocket_turn_scope,
    )
    from kohaku.session.workspace_focus import WorkspaceFocusOwner
    from kohaku.webui.inbound_commands import steering_target_error
    from kohaku.webui.metadata import (
        WEBSOCKET_TURN_OWNER_METADATA_KEY,
        WEBUI_REQUEST_INTENT_METADATA_KEY,
        WEBUI_TARGET_TURN_METADATA_KEY,
        WEBUI_TURN_METADATA_KEY,
    )

    home = tmp_path / "agent"
    project_a = tmp_path / "project-a"
    project_b = tmp_path / "project-b"
    instance = tmp_path / "instance"
    for directory in (home, project_a, project_b):
        directory.mkdir()

    chat_id = "steer-after-select-workspace"
    key = f"websocket:{chat_id}"
    manager = SessionManager(home, sessions_root=tmp_path / "sessions")
    grants = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    snap = grants.upsert(
        {"path": str(project_a), "file_access": "read_write", "commands": True},
        expected_revision=grants.snapshot().revision,
    )
    grants.upsert(
        {"path": str(project_b), "file_access": "read_write", "commands": True},
        expected_revision=snap.revision,
    )
    scope_a = build_workspace_scope(project_a, "restricted", selection_source="tool")
    session = Session(key, metadata={"webui": True, WORKSPACE_SCOPE_METADATA_KEY: scope_a.metadata()})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    controller = WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants,
        native_supervisor_available=True,
    )

    turn_owner = register_queued_websocket_turn_if_idle(
        chat_id,
        "turn-1",
        workspace_scope=scope_a.metadata(),
    )
    assert turn_owner is not None
    run_control = SessionRunController()
    mailbox: asyncio.Queue[InboundMessage] = asyncio.Queue(maxsize=20)
    fake_loop = SimpleNamespace(
        run_control=run_control,
        sessions=manager,
        _source_activity_admissions={},
        _pending_republish={},
    )
    fake_loop._has_current_steer_full_reference = partial(
        AgentLoop._has_current_steer_full_reference, fake_loop,
    )
    admit = partial(AgentLoop._admit_run_steer, fake_loop, key, "run-1")
    root_task = asyncio.create_task(asyncio.sleep(60))
    handle = ActiveRunHandle(
        run_id="run-1",
        turn_id="turn-1",
        source_incarnation="inc-1",
        state="running",
        cancel_requested=False,
        active_task=root_task,
        workspace_scope=dict[str, object](scope_a.metadata()),
        started_at=1.0,
        harness_kind="native",
        steer_mailbox=mailbox,
        adapter=TaskRunControlAdapter(root_task, admit_steer=admit),
        can_steer=True,
    )
    run_control.register(key, handle)

    policy = ResourceAccessPolicy(
        workspace=home,
        context_manager=ContextRepoManager(),
        folder_grants=grants.view,
        managed_webui_only=True,
        sandbox_default=True,
    )
    focus_owner = WorkspaceFocusOwner(
        sessions=manager,
        agent_home=home,
        grants=grants.view,
        policy=policy,
        catalog=RepositoryCatalog.for_workspace(home, sessions_root=manager.sessions_root),
        run_control=run_control,
    )

    execution_owner = SimpleNamespace(validate_dispatch=lambda: None)
    turn_ctx = RunTurnContext(
        run_id="run-1",
        session_key=key,
        request=TurnRequest(
            source=TurnSource.GATEWAY,
            session_key=key,
            content="investigate strata",
            metadata={
                WEBUI_TURN_METADATA_KEY: "turn-1",
                WEBSOCKET_TURN_OWNER_METADATA_KEY: turn_owner,
            },
        ),
        execution_owner=execution_owner,  # type: ignore[arg-type]
    )
    req_token = bind_request_context(RequestContext(
        channel="websocket",
        chat_id=chat_id,
        session_key=key,
        persistent_session=True,
        metadata={
            WEBUI_TURN_METADATA_KEY: "turn-1",
            WEBSOCKET_TURN_OWNER_METADATA_KEY: turn_owner,
        },
    ))
    ws_token = bind_workspace_scope(scope_a, permission_owner=manager.desktop_permissions)
    try:
        # 1. Agent calls select_workspace mid-turn to switch from project_a -> project_b.
        select_result = await focus_owner.select_from_tool(
            turn_ctx,
            action="select",
            path=str(project_b),
        )
        assert "project-b" in select_result

        expected_b = build_workspace_scope(project_b, "restricted", selection_source="tool").metadata()
        assert websocket_turn_scope(chat_id) == expected_b
        assert handle.workspace_scope == expected_b

        steer_envelope = {
            "request_intent": "steer",
            "target_turn_id": "turn-1",
            "content": "do not edit strata",
        }
        steer_scope = controller.scope_for_message(
            steer_envelope,
            chat_id=chat_id,
            chat_running=True,
            controls_available=True,
        )
        assert steer_scope.metadata() == expected_b
        assert steering_target_error(steer_envelope, chat_id=chat_id, scope=steer_scope) is None

        steer_msg = InboundMessage(
            channel="websocket",
            sender_id="user",
            chat_id=chat_id,
            content="do not edit strata",
            metadata={
                WEBUI_REQUEST_INTENT_METADATA_KEY: "steer",
                WEBUI_TARGET_TURN_METADATA_KEY: "turn-1",
                WORKSPACE_SCOPE_METADATA_KEY: steer_scope.metadata(),
            },
        )
        assert await run_control.enqueue_steer(key, steer_msg, turn_id="turn-1") is True
        assert mailbox.get_nowait() is steer_msg

        # 2. Agent calls select_workspace(action="clear") back to agent_home; steer still works.
        clear_result = await focus_owner.select_from_tool(turn_ctx, action="clear")
        assert "agent" in clear_result
        expected_home = build_workspace_scope(home, "restricted", selection_source="user").metadata()
        assert websocket_turn_scope(chat_id) == expected_home
        assert handle.workspace_scope == expected_home

        steer_scope_home = controller.scope_for_message(
            steer_envelope,
            chat_id=chat_id,
            chat_running=True,
            controls_available=True,
        )
        assert steering_target_error(steer_envelope, chat_id=chat_id, scope=steer_scope_home) is None
        steer_msg_home = InboundMessage(
            channel="websocket",
            sender_id="user",
            chat_id=chat_id,
            content="continue in home",
            metadata={
                WEBUI_REQUEST_INTENT_METADATA_KEY: "steer",
                WEBUI_TARGET_TURN_METADATA_KEY: "turn-1",
                WORKSPACE_SCOPE_METADATA_KEY: steer_scope_home.metadata(),
            },
        )
        assert await run_control.enqueue_steer(key, steer_msg_home, turn_id="turn-1") is True
        assert mailbox.get_nowait() is steer_msg_home
    finally:
        reset_workspace_scope(ws_token)
        reset_request_context(req_token)
        root_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await root_task
        clear_websocket_turn_if_current(chat_id, turn_owner)


@pytest.mark.asyncio
async def test_steer_admits_mid_turn_restricted_to_full_upgrade_through_run_controller(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Mid-turn restricted -> full upgrade must pass both ingress and _admit_run_steer."""
    import asyncio
    from functools import partial
    from types import SimpleNamespace

    from kohaku.agent.loop import AgentLoop
    from kohaku.agent.run_control import (
        ActiveRunHandle,
        SessionRunController,
        TaskRunControlAdapter,
    )
    from kohaku.agent.tools import native_process
    from kohaku.bus.events import InboundMessage
    from kohaku.security.desktop_permissions import attach_full_permission_to_message
    from kohaku.security.workspace_access import (
        WORKSPACE_SCOPE_METADATA_KEY,
        build_workspace_scope,
    )
    from kohaku.session.webui_turns import (
        clear_websocket_turn_if_current,
        register_queued_websocket_turn_if_idle,
        upgrade_websocket_turn_scope_to_full,
        websocket_turn_scope,
    )
    from kohaku.webui.inbound_commands import steering_target_error

    monkeypatch.setattr(native_process, "native_supervisor_available", lambda: True)
    home = tmp_path / "agent"
    project = tmp_path / "project"
    instance = tmp_path / "instance"
    home.mkdir()
    project.mkdir()

    chat_id = "steer-full-admit"
    key = f"websocket:{chat_id}"
    manager = SessionManager(home, sessions_root=tmp_path / "sessions")
    grants = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    controller = WebUIWorkspaceController(
        session_manager=manager,
        default_workspace=home,
        default_restrict_to_workspace=True,
        grant_store=grants,
        native_supervisor_available=True,
    )
    # Start in restricted mode with selection_source="tool" (e.g., from select_workspace).
    restricted_scope = build_workspace_scope(project, "restricted", selection_source="tool")
    session = Session(key, metadata={"webui": True, WORKSPACE_SCOPE_METADATA_KEY: restricted_scope.metadata()})
    manager._jsonl_store.save(session)
    manager._jsonl_store.source.upgrade_source_session(
        key,
        expected_revision=session.revision,
        expected_generation=session.generation,
        expected_incarnation=session.incarnation,
    )
    owner = manager.desktop_permissions
    source = controller._source_binding(key)
    assert source is not None

    turn_owner = register_queued_websocket_turn_if_idle(
        chat_id,
        "turn-1",
        workspace_scope=restricted_scope.metadata(),
    )
    assert turn_owner is not None
    run_control = SessionRunController()
    mailbox: asyncio.Queue[InboundMessage] = asyncio.Queue(maxsize=20)
    fake_loop = SimpleNamespace(
        run_control=run_control,
        sessions=manager,
        _source_activity_admissions={},
        _pending_republish={},
    )
    fake_loop._has_current_steer_full_reference = partial(
        AgentLoop._has_current_steer_full_reference, fake_loop,
    )
    admit = partial(AgentLoop._admit_run_steer, fake_loop, key, "run-1")
    root_task = asyncio.create_task(asyncio.sleep(60))
    handle = ActiveRunHandle(
        run_id="run-1",
        turn_id="turn-1",
        source_incarnation=source["incarnation"],
        state="running",
        cancel_requested=False,
        active_task=root_task,
        workspace_scope=dict[str, object](restricted_scope.metadata()),
        started_at=1.0,
        harness_kind="native",
        steer_mailbox=mailbox,
        adapter=TaskRunControlAdapter(root_task, admit_steer=admit),
        can_steer=True,
    )
    run_control.register(key, handle)
    try:
        initial = controller._permission_projection(
            key, source, can_enable_full=True, unavailable_reason=None,
        )
        enabled = controller.set_permission_mode({
            "chat_id": chat_id,
            "mode": "full",
            "expected_runtime_id": owner.runtime_id,
            "expected_permission_revision": initial["revision"],
        }, local_ui=True)
        assert "error" not in enabled

        steer_envelope = {
            "request_intent": "steer",
            "target_turn_id": "turn-1",
            "content": "go full",
        }
        steer_scope = controller.scope_for_message(
            steer_envelope,
            chat_id=chat_id,
            chat_running=True,
            controls_available=True,
        )
        assert steer_scope.access_mode == "full"
        assert steer_scope.selection_source == "tool"
        assert steering_target_error(steer_envelope, chat_id=chat_id, scope=steer_scope) is None

        # Without a valid Full reference attached, _admit_run_steer must still reject the escalation.
        unauth_msg = InboundMessage(
            channel="websocket",
            sender_id="user",
            chat_id=chat_id,
            content="forged full",
            metadata={WORKSPACE_SCOPE_METADATA_KEY: steer_scope.metadata()},
        )
        assert await run_control.enqueue_steer(key, unauth_msg, turn_id="turn-1") is False

        # With an authorized Full reference, _admit_run_steer admits and upgrades handle.workspace_scope.
        full_ref = controller.ingress_full_reference(chat_id, local_ui=True, request_turn_id="steer-1")
        assert full_ref is not None
        controller.mark_full_request_admitted(chat_id)
        assert upgrade_websocket_turn_scope_to_full(chat_id, str(steer_scope.project_path))
        assert websocket_turn_scope(chat_id) == steer_scope.metadata()

        auth_msg = InboundMessage(
            channel="websocket",
            sender_id="user",
            chat_id=chat_id,
            content="go full",
            metadata={WORKSPACE_SCOPE_METADATA_KEY: steer_scope.metadata()},
        )
        attach_full_permission_to_message(auth_msg, full_ref)
        assert await run_control.enqueue_steer(key, auth_msg, turn_id="turn-1") is True
        assert mailbox.get_nowait() is auth_msg
        assert handle.workspace_scope == steer_scope.metadata()

        # A second steer after the upgrade also succeeds on both ingress and run_control.
        assert steering_target_error(steer_envelope, chat_id=chat_id, scope=steer_scope) is None
        second_msg = InboundMessage(
            channel="websocket",
            sender_id="user",
            chat_id=chat_id,
            content="second steer",
            metadata={WORKSPACE_SCOPE_METADATA_KEY: steer_scope.metadata()},
        )
        assert await run_control.enqueue_steer(key, second_msg, turn_id="turn-1") is True
        assert mailbox.get_nowait() is second_msg
    finally:
        root_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await root_task
        clear_websocket_turn_if_current(chat_id, turn_owner)


def test_update_websocket_turn_scope_guards_turn_identity() -> None:
    from kohaku.session.webui_turns import (
        clear_websocket_turn_if_current,
        register_queued_websocket_turn_if_idle,
        update_websocket_turn_scope,
        websocket_turn_scope,
    )

    chat_id = "update-turn-scope-guard"
    owner = register_queued_websocket_turn_if_idle(
        chat_id,
        "turn-live",
        workspace_scope={"project_path": "/a", "access_mode": "restricted"},
    )
    assert owner is not None
    try:
        assert update_websocket_turn_scope(
            chat_id,
            {"project_path": "/b", "access_mode": "restricted"},
            owner=owner,
            turn_id="turn-other",
        ) is False
        assert websocket_turn_scope(chat_id) == {"project_path": "/a", "access_mode": "restricted"}

        assert update_websocket_turn_scope(
            chat_id,
            {"project_path": "/b", "access_mode": "restricted"},
            owner=owner,
            turn_id="turn-live",
        ) is True
        assert websocket_turn_scope(chat_id) == {"project_path": "/b", "access_mode": "restricted"}
    finally:
        clear_websocket_turn_if_current(chat_id, owner)
