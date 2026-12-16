import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest

from kohaku.projects.checkout_overlap import Writer, assess_checkout_overlap
from kohaku.projects.worktree import (
    VerifiedWorktree,
    WorktreeError,
    WorktreePreview,
    create_worktree,
    preview_worktree,
    reconcile_worktree,
)


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), "-c", "user.name=Test", "-c", "user.email=test@example.org",
         "-c", "commit.gpgSign=false", *args], text=True,
    ).strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path.resolve() / "source repo"
    root.mkdir()
    git(root, "init", "-b", "main")
    (root / "file").write_text("original")
    git(root, "add", "file")
    git(root, "commit", "-m", "initial")
    return root


def preview(root: Path, branch: str = "task/test", dest: Path | None = None) -> WorktreePreview:
    return preview_worktree(
        owner_id="alice", source=root, branch=branch, destination=dest or root.parent / "new tree"
    )


def create(p: WorktreePreview, *writers: Writer) -> VerifiedWorktree:
    return create_worktree(p, actor_id="alice", confirmed_digest=p.digest, writers=lambda: writers)


def recover(p: WorktreePreview) -> VerifiedWorktree:
    return reconcile_worktree(p, actor_id="alice", confirmed_digest=p.digest)


@pytest.mark.parametrize("linked", [True, False])
def test_isolation(repo: Path, linked: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    if linked:
        git(repo, "worktree", "add", "--detach", "../linked")
        repo = repo.parent / "linked"
    alias = repo.parent / "alias"
    alias.symlink_to(repo, target_is_directory=True)
    (repo / "file").write_text("staged")
    git(repo, "add", "file")
    (repo / "file").write_text("unstaged")
    (repo / "extra").write_text("untracked")
    before = git(repo, "status", "--porcelain")
    p = preview(alias)
    assert p.source == repo and p.base_commit == git(repo, "rev-parse", "HEAD")
    assert all(word in p.notice for word in ("refs", "databases", "ports", "outputs", "integrate"))
    with monkeypatch.context() as env:
        env.setenv("GIT_DIR", str(repo.parent / "bogus"))
        result = create(p)
    assert result == VerifiedWorktree(p.destination, p.branch, p.base_commit)
    assert (result.root / "file").read_text() == "original"
    assert not (result.root / "extra").exists()
    (result.root / "file").write_text("independent")
    git(result.root, "commit", "-am", "separate")
    assert git(repo, "status", "--porcelain") == before
    assert git(repo, "show", ":file") == "staged"
    assert git(repo, "rev-parse", "HEAD") == p.base_commit
    assert (repo / "file").read_text() == "unstaged"
    assert (repo / "extra").read_text() == "untracked"
    assert assess_checkout_overlap(alias, [Writer("new", result.root)]).status == "safe"
    with pytest.raises(WorktreeError):
        recover(p)


def test_exact_confirmation(repo: Path) -> None:
    p = preview(repo)
    for changed in (replace(p, branch="other"), replace(p, destination=repo.parent / "other"),
                    replace(p, notice=""), preview(repo)):
        with pytest.raises(WorktreeError, match="confirmation"):
            create_worktree(changed, actor_id="alice", confirmed_digest=p.digest, writers=tuple)
    for actor, digest in (("bob", p.digest), ("alice", "")):
        with pytest.raises(WorktreeError, match="confirmation"):
            create_worktree(p, actor_id=actor, confirmed_digest=digest, writers=tuple)
    assert not p.destination.exists()


def test_writers(repo: Path) -> None:
    p = preview(repo)
    alias = repo.parent / "alias"
    alias.symlink_to(repo, target_is_directory=True)
    for writer in (Writer("unknown", None), Writer("helper", alias, "helper"),
                   Writer("shell", repo, "process"), Writer("missing", None, "assignment"),
                   Writer("other", repo.parent, "assignment")):
        with pytest.raises(WorktreeError):
            create(p, writer)
    assert not p.destination.exists()
    git(repo, "worktree", "add", "--detach", "../other")
    create(p, Writer("unrelated", repo.parent / "other", "helper"))


def test_overlapping_paths(repo: Path) -> None:
    alias = repo.parent / "alias"
    alias.symlink_to(repo, target_is_directory=True)
    dangling = repo.parent / "broken"
    dangling.symlink_to(repo.parent / "missing")
    for path in (repo, alias / "nested", repo / ".git" / "bad", dangling, repo.parent,
                 repo.parent / "missing" / "child", Path("relative")):
        with pytest.raises((WorktreeError, OSError)):
            preview(repo, dest=path)


@pytest.mark.parametrize("change", ["head", "repo", "parent", "alias", "branch", "empty", "file"])
def test_revalidation(repo: Path, change: str) -> None:
    parent = repo.parent / "target"
    parent.mkdir()
    alias = repo.parent / "alias"
    alias.symlink_to(parent, target_is_directory=True)
    p = preview(repo, dest=alias / "new")
    if change == "head":
        git(repo, "commit", "--allow-empty", "-m", "advance")
    elif change == "repo":
        old = repo.rename(repo.parent / "old")
        git(old, "clone", str(old), str(repo))
    elif change == "parent":
        parent.rename(repo.parent / "old")
        parent.mkdir()
    elif change == "alias":
        alias.unlink()
        alias.symlink_to(repo.parent, target_is_directory=True)
    elif change == "branch":
        git(repo, "branch", p.branch)
    elif change == "empty":
        p.destination.mkdir()
    else:
        p.destination.write_text("preserve")
    with pytest.raises(WorktreeError):
        create(p)
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1
    if change == "file":
        assert p.destination.read_text() == "preserve"


@pytest.mark.parametrize("branch", ["main", "--force", "bad name", "@{-1}", "HEAD", ""])
def test_invalid_or_existing_branch(repo: Path, branch: str) -> None:
    with pytest.raises(WorktreeError):
        preview(repo, branch)


@pytest.mark.parametrize("race", ["same", "destination", "branch"])
def test_competing_creations(repo: Path, race: str) -> None:
    first = preview(repo)
    second = first
    if race == "destination":
        second = preview(repo, "different")
    if race == "branch":
        second = preview(repo, dest=repo.parent / "different")
    barrier = Barrier(2)

    def submit(p: WorktreePreview) -> VerifiedWorktree | None:
        barrier.wait(timeout=10)
        try:
            return create(p)
        except (WorktreeError, FileExistsError):
            return None

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(submit, [first, second]))
    assert results.count(None) == 1
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 2


def test_lost_acknowledgement(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = preview(repo)
    original = subprocess.run

    def lose_reply(*args, **kwargs):
        result = original(*args, **kwargs)
        if "add" in args[0]:
            assert result.returncode == 0
            raise TimeoutError
        return result

    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "run", lose_reply)
        with pytest.raises(TimeoutError):
            create(p)
    expected = VerifiedWorktree(p.destination, p.branch, p.base_commit)
    assert recover(p) == recover(p) == expected
    with pytest.raises(WorktreeError):
        create(p)
    git(p.destination, "switch", "--detach")
    with pytest.raises(WorktreeError):
        recover(p)


def test_never_adopt_unrelated_checkout(repo: Path) -> None:
    p = preview(repo)
    git(repo, "worktree", "add", "-b", p.branch, str(p.destination), p.base_commit)
    with pytest.raises((OSError, WorktreeError)):
        recover(p)
    with pytest.raises(WorktreeError):
        create(p)


def test_namespace_collisions(repo: Path) -> None:
    git(repo, "branch", "task/other")
    preview(repo)
    for name in ("task", "task/other/nested"):
        with pytest.raises(WorktreeError):
            preview(repo, branch=name)


def test_recovery_refuses_incomplete_checkout(repo: Path) -> None:
    p = preview(repo)
    create(p)
    (p.destination / "file").unlink()
    with pytest.raises(WorktreeError):
        recover(p)
    assert not (p.destination / "file").exists()


def test_recovery_rechecks_owner_and_refuses_replay_after_move(repo: Path) -> None:
    p = preview(repo)
    create(p)
    with pytest.raises(WorktreeError):
        reconcile_worktree(p, actor_id="bob", confirmed_digest=p.digest)
    git(repo, "worktree", "move", str(p.destination), "../moved")
    git(repo.parent / "moved", "branch", "-m", "renamed")
    with pytest.raises(FileExistsError):
        create(p)
    assert not p.destination.exists()
