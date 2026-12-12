"""A selected project's verified linked worktrees share its Sandbox write scope."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from kohaku.agent.tools.context import RequestContext, request_context
from kohaku.agent.tools.sandbox import _managed_mounts
from kohaku.context_repo import ContextRepoManager, ResourceAccessPolicy
from kohaku.context_repo.policy import FolderAccessNeededError
from kohaku.security.folder_grants import FolderGrantStore
from kohaku.security.workspace_access import (
    WorkspaceScope,
    bind_workspace_scope,
    build_workspace_scope,
    reset_workspace_scope,
)

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required")


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
    )


def _overlaps_none(_path: Path) -> bool:
    return False


def _setup(tmp_path: Path) -> tuple[Path, Path, Path, FolderGrantStore, ResourceAccessPolicy]:
    home = tmp_path / "agent-home"
    project = tmp_path / "selected-project"
    home.mkdir()
    project.mkdir()
    _git("init", "-q", "-b", "main", cwd=project)
    _git("commit", "-q", "--allow-empty", "-m", "init", cwd=project)
    worktree = tmp_path / "worktrees" / "feature"
    _git("worktree", "add", "-q", "-b", "feature", str(worktree), cwd=project)
    instance = tmp_path / "instance"
    store = FolderGrantStore(
        agent_home=home,
        instance_root=instance,
        path=instance / "webui" / "folder-grants.json",
    )
    policy = ResourceAccessPolicy(
        workspace=home,
        context_manager=ContextRepoManager(),
        folder_grants=store.view,
        managed_webui_only=True,
        sandbox_default=True,
    )
    return home, project, worktree.resolve(), store, policy


def _request(home: Path, scope: WorkspaceScope) -> RequestContext:
    return RequestContext(
        channel="websocket",
        chat_id="ws-worktree",
        session_key="websocket:ws-worktree",
        workspace=home,
        workspace_scope=scope,
        persistent_session=True,
    )


def test_linked_worktree_of_user_selected_project_is_writable(tmp_path: Path) -> None:
    home, project, worktree, store, policy = _setup(tmp_path)
    unrelated = tmp_path / "worktrees" / "unrelated"
    unrelated.mkdir()
    scope = build_workspace_scope(project, "restricted", source_channel="websocket")
    token = bind_workspace_scope(scope)
    try:
        with request_context(_request(home, scope)):
            assert policy.implicit_writable_worktrees() == (worktree,)
            policy.validate_path(worktree / "src" / "brand.ts", "write")
            policy.validate_path(worktree / "README.md", "edit")
            with pytest.raises(FolderAccessNeededError):
                policy.validate_path(unrelated / "notes.txt", "write")

            roots, _ = policy.readable_roots_summary()
            assert str(worktree) in roots

            _home, _working, mounts = _managed_mounts(
                cwd=worktree,
                agent_home=home,
                grants=store.view,
                workspace_root=policy.implicit_writable_workspace(),
                worktree_roots=policy.implicit_writable_worktrees(),
                include_folder_grants=True,
                grant_snapshot=None,
                task_roots=(),
                read_generated_media=False,
                overlaps_system_control=_overlaps_none,
                system_control_error="system control",
            )
            assert (project.resolve(), True, 0) in mounts
            assert (worktree, True, 0) in mounts
            assert all(root != unrelated.resolve() for root, _w, _p in mounts)
    finally:
        reset_workspace_scope(token)


def test_worktrees_follow_only_a_user_selected_project(tmp_path: Path) -> None:
    home, project, worktree, _store, policy = _setup(tmp_path)
    scope = build_workspace_scope(
        project, "restricted", source_channel="websocket", selection_source="tool",
    )
    token = bind_workspace_scope(scope)
    try:
        with request_context(_request(home, scope)):
            assert policy.implicit_writable_workspace() is None
            assert policy.implicit_writable_worktrees() == ()
            with pytest.raises(FolderAccessNeededError):
                policy.validate_path(worktree / "src" / "brand.ts", "write")
    finally:
        reset_workspace_scope(token)


def test_read_only_grant_still_overrides_a_linked_worktree(tmp_path: Path) -> None:
    home, project, worktree, store, policy = _setup(tmp_path)
    locked = worktree / "vendor"
    locked.mkdir()
    store.upsert(
        {"path": str(locked), "file_access": "read_only", "commands": False},
        expected_revision=0,
    )
    scope = build_workspace_scope(project, "restricted", source_channel="websocket")
    token = bind_workspace_scope(scope)
    try:
        with request_context(_request(home, scope)):
            policy.validate_path(worktree / "app.ts", "write")
            with pytest.raises(PermissionError):
                policy.validate_path(locked / "lib.ts", "write")
    finally:
        reset_workspace_scope(token)


def test_removed_worktree_is_no_longer_writable(tmp_path: Path) -> None:
    home, project, worktree, _store, policy = _setup(tmp_path)
    _git("worktree", "remove", str(worktree), cwd=project)
    worktree.mkdir(parents=True)
    scope = build_workspace_scope(project, "restricted", source_channel="websocket")
    token = bind_workspace_scope(scope)
    try:
        with request_context(_request(home, scope)):
            assert policy.implicit_writable_worktrees() == ()
            with pytest.raises(FolderAccessNeededError):
                policy.validate_path(worktree / "file.ts", "write")
    finally:
        reset_workspace_scope(token)
