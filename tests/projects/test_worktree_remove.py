"""Finished worktree removal preserves branches and all uncommitted paths."""

from dataclasses import replace
from pathlib import Path

import pytest

from kohaku.projects.checkout_overlap import Writer
from kohaku.projects.worktree import (
    WorktreeDirtyError,
    WorktreeError,
    WorktreeInUseError,
    WorktreePreview,
    _receipt,
    remove_worktree,
)
from tests.projects.test_worktree import create, git, preview
from tests.projects.test_worktree import repo as repo


def remove(p: WorktreePreview, *writers: Writer) -> str:
    return remove_worktree(p, actor_id="alice", confirmed_digest=p.digest, writers=lambda: writers)


@pytest.fixture
def finished(repo: Path) -> WorktreePreview:
    p = preview(repo)
    create(p)
    (p.destination / "file").write_text("worker commit")
    git(p.destination, "commit", "-am", "worker finished")
    return p


def test_clean_removal_keeps_worker_branch_and_removes_receipts(finished: WorktreePreview) -> None:
    p = finished
    commit = git(p.destination, "rev-parse", "HEAD")
    assert remove(p) == "removed"
    assert not p.destination.exists()
    assert git(p.source, "rev-parse", p.branch) == commit
    assert not _receipt(p).exists()
    assert str(p.destination) not in git(p.source, "worktree", "list", "--porcelain")
    assert remove(p) == "already_removed"


@pytest.mark.parametrize("kind", ["modified", "staged", "untracked"])
def test_dirty_paths_are_preserved(finished: WorktreePreview, kind: str) -> None:
    p = finished
    name = "extra file\nwith newline" if kind == "untracked" else "file"
    (p.destination / name).write_text("preserve")
    if kind == "staged":
        git(p.destination, "add", name)
    with pytest.raises(WorktreeDirtyError) as error:
        remove(p)
    assert error.value.path == str(p.destination)
    assert error.value.files == [name] and error.value.total == 1
    assert (p.destination / name).read_text() == "preserve"
    assert _receipt(p).is_file()
    assert str(p.destination) in git(p.source, "worktree", "list", "--porcelain")


def test_dirty_list_is_sorted_and_bounded(finished: WorktreePreview) -> None:
    names = [f"untracked {i:03}" for i in range(57)]
    for name in reversed(names):
        (finished.destination / name).touch()
    with pytest.raises(WorktreeDirtyError) as error:
        remove(finished)
    assert error.value.files == names[:50] and error.value.total == 57


def test_staged_rename_reports_both_paths(finished: WorktreePreview) -> None:
    git(finished.destination, "mv", "file", "new file")
    with pytest.raises(WorktreeDirtyError) as error:
        remove(finished)
    assert error.value.files == ["file", "new file"]


def test_ignored_files_follow_git_removal_semantics(finished: WorktreePreview) -> None:
    (finished.destination / ".gitignore").write_text("build/\n")
    git(finished.destination, "add", ".gitignore")
    git(finished.destination, "commit", "-m", "ignore build output")
    (finished.destination / "build").mkdir()
    (finished.destination / "build" / "output").write_text("generated")
    assert remove(finished) == "removed"
    assert not finished.destination.exists()


@pytest.mark.parametrize("kind", ["inside", "unknown", "missing", "covering"])
def test_writers_block(finished: WorktreePreview, kind: str) -> None:
    child = finished.destination / "nested"
    child.mkdir()
    writers = {
        "inside": Writer("run", child, "process"),
        "unknown": Writer("unknown", finished.source, "unknown"),
        "missing": Writer("helper", None, "helper"),
        "covering": Writer("run", finished.destination.parent, "process"),
    }
    with pytest.raises(WorktreeInUseError):
        remove(finished, writers[kind])
    assert finished.destination.is_dir()


def test_unrelated_writer_does_not_block(finished: WorktreePreview) -> None:
    assert remove(finished, Writer("other", finished.source, "process")) == "removed"


@pytest.mark.parametrize("tamper", ["symlink", "mismatch", "failed", "missing_receipt", "receipt_symlink", "branch", "locked", "unregistered", "foreign"])
def test_unverified_worktree_is_never_removed(finished: WorktreePreview, tamper: str) -> None:
    p = finished
    receipt = _receipt(p)
    if tamper == "symlink":
        moved = p.destination.with_name("moved")
        p.destination.rename(moved)
        p.destination.symlink_to(moved, target_is_directory=True)
    elif tamper == "mismatch":
        receipt.write_text("wrong identity")
    elif tamper == "failed":
        receipt.write_text(receipt.read_text() + " failed")
    elif tamper == "missing_receipt":
        receipt.unlink()
    elif tamper == "receipt_symlink":
        other = receipt.with_name("other-receipt")
        receipt.rename(other)
        receipt.symlink_to(other)
    elif tamper == "branch":
        git(p.destination, "switch", "-c", "other")
    elif tamper == "locked":
        git(p.source, "worktree", "lock", str(p.destination))
    elif tamper == "unregistered":
        git(p.source, "worktree", "remove", str(p.destination))
        p.destination.mkdir()
        (p.destination / "preserve").touch()
    else:
        p.destination.rename(p.destination.with_name("original-tree"))
        p.destination.mkdir()
        git(p.destination, "init", "-b", "other")
    with pytest.raises(WorktreeError):
        remove(p)
    assert p.destination.exists()


def test_missing_directory_still_registered_refuses(finished: WorktreePreview) -> None:
    finished.destination.rename(finished.destination.with_name("moved"))
    with pytest.raises(WorktreeError):
        remove(finished)


def test_main_checkout_is_never_removed(finished: WorktreePreview) -> None:
    p = replace(finished, destination=finished.source, destination_path=finished.source)
    with pytest.raises(WorktreeError):
        remove(p)
    assert finished.source.is_dir()
    assert git(finished.source, "branch", "--show-current") == "main"


def test_owner_and_confirmation_are_required(finished: WorktreePreview) -> None:
    for actor, digest in (("bob", finished.digest), ("alice", "wrong")):
        with pytest.raises(WorktreeError, match="confirmation"):
            remove_worktree(finished, actor_id=actor, confirmed_digest=digest, writers=tuple)
    assert finished.destination.exists()
