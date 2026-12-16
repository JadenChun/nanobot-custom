import subprocess
from pathlib import Path

from kohaku.projects.checkout_overlap import Writer, assess_checkout_overlap


def test_git_worktrees(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True)

    git("init", "repo")
    git(
        "-C",
        "repo",
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "commit",
        "--allow-empty",
        "-m",
        "init",
    )
    git("-C", "repo", "worktree", "add", "--detach", "../other")
    repo = tmp_path / "repo"
    target = repo / "src"
    target.mkdir()
    (repo / "docs").mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(repo / "docs")
    safe = assess_checkout_overlap(target, [Writer("second", tmp_path / "other", "assignment")])
    assert safe.status == "safe" and safe.git_worktree_root == repo.resolve()
    for root in (repo, target, alias):
        writers = [Writer("sibling", root, "assignment")]
        assert assess_checkout_overlap(target, writers).status == "refused_overlap"
        manual = assess_checkout_overlap(target, writers, allow_manual_overlap_override=True)
        assert manual.status == "warning" and manual.warnings and manual.requires_manual_override


def test_writers(tmp_path: Path) -> None:
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path)
    writers = (
        Writer("a", alias, "helper"),
        Writer("b", tmp_path, "process"),
        Writer("external", None),
    )
    result = assess_checkout_overlap(tmp_path, writers)
    assert result.conflicting_writers == writers and result.status == "refused_overlap"
    assert assess_checkout_overlap(None, []).status == "refused_overlap"
