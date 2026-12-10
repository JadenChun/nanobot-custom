"""Tests for verified linked Git worktree discovery."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from kohaku.security.linked_worktrees import linked_worktree_roots

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required")


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        env={
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_CONFIG_SYSTEM": "/dev/null",
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
            "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
        },
    )


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    _git("init", "-q", "-b", "main", cwd=project)
    (project / "README.md").write_text("x\n")
    _git("add", "README.md", cwd=project)
    _git("commit", "-q", "-m", "init", cwd=project)
    return project.resolve()


def test_real_linked_worktree_is_discovered(tmp_path: Path) -> None:
    project = _project(tmp_path)
    worktree = tmp_path / "elsewhere" / "feature"
    _git("worktree", "add", "-q", "-b", "feature", str(worktree), cwd=project)

    assert linked_worktree_roots(project) == (worktree.resolve(),)


def test_relative_worktree_paths_are_discovered(tmp_path: Path) -> None:
    project = _project(tmp_path)
    worktree = tmp_path / "rel" / "feature"
    _git("-c", "worktree.useRelativePaths=true", "worktree", "add", "-q", "-b", "feature",
         str(worktree), cwd=project)

    assert linked_worktree_roots(project) == (worktree.resolve(),)


def test_project_without_worktrees_or_git_yields_nothing(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    assert linked_worktree_roots(plain) == ()
    assert linked_worktree_roots(_project(tmp_path)) == ()
    assert linked_worktree_roots(tmp_path / "missing") == ()


def test_forged_project_record_without_back_pointer_is_ignored(tmp_path: Path) -> None:
    project = _project(tmp_path)
    target = tmp_path / "victim"
    target.mkdir()
    admin = project / ".git" / "worktrees" / "forged"
    admin.mkdir(parents=True)
    (admin / "gitdir").write_text(f"{target / '.git'}\n")

    assert linked_worktree_roots(project) == ()


def test_back_pointer_to_another_repository_is_ignored(tmp_path: Path) -> None:
    project = _project(tmp_path)
    other_parent = tmp_path / "other-parent"
    other_parent.mkdir()
    other = _project(other_parent)
    worktree = tmp_path / "other-wt"
    _git("worktree", "add", "-q", "-b", "other", str(worktree), cwd=other)
    # Copy the other repository's record into this project under the same name.
    admin = project / ".git" / "worktrees" / "other-wt"
    admin.mkdir(parents=True)
    (admin / "gitdir").write_text(f"{worktree.resolve() / '.git'}\n")

    assert linked_worktree_roots(project) == ()


def test_symlinked_admin_entry_cannot_borrow_another_repository(tmp_path: Path) -> None:
    project = _project(tmp_path)
    other_parent = tmp_path / "other-parent"
    other_parent.mkdir()
    other = _project(other_parent)
    worktree = tmp_path / "other-wt"
    _git("worktree", "add", "-q", "-b", "other", str(worktree), cwd=other)
    worktrees_dir = project / ".git" / "worktrees"
    worktrees_dir.mkdir()
    (worktrees_dir / "other-wt").symlink_to(other / ".git" / "worktrees" / "other-wt")

    assert linked_worktree_roots(project) == ()


def test_symlinked_back_pointer_file_is_ignored(tmp_path: Path) -> None:
    project = _project(tmp_path)
    worktree = tmp_path / "wt"
    _git("worktree", "add", "-q", "-b", "feature", str(worktree), cwd=project)
    real = tmp_path / "real-dotgit"
    (worktree / ".git").rename(real)
    (worktree / ".git").symlink_to(real)

    assert linked_worktree_roots(project) == ()


def test_worktree_containing_the_project_is_ignored(tmp_path: Path) -> None:
    project = _project(tmp_path)
    # Forge both sides so that the "worktree" would be the project's parent.
    admin = project / ".git" / "worktrees" / "parent"
    admin.mkdir(parents=True)
    (admin / "gitdir").write_text(f"{tmp_path.resolve() / '.git'}\n")
    (tmp_path / ".git").write_text(f"gitdir: {admin}\n")

    assert linked_worktree_roots(project) == ()
