"""Real-repository tests for the workspace changes backend."""

from __future__ import annotations

import os
import stat
import subprocess
import time
from pathlib import Path

import pytest

from kohaku.webui import workspace_changes as wc
from kohaku.webui.workspace_changes import (
    WorkspaceChangesError,
    workspace_change_diff,
    workspace_changes,
)


def git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True, env=env
    ).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "t@example.com")
    git(root, "config", "user.name", "Tester")
    git(root, "config", "commit.gpgsign", "false")
    (root / "a.txt").write_text("a\nb\n")
    (root / "gone.txt").write_text("1\n2\n3\n")
    (root / "old_name.txt").write_text("".join(f"line {i}\n" for i in range(20)))
    git(root, "add", ".")
    git(root, "commit", "-qm", "init")
    return root


def by_path(payload: dict) -> dict[str, dict]:
    return {entry["path"]: entry for entry in payload["files"]}


async def test_uncommitted_reports_every_change_kind(repo: Path) -> None:
    (repo / "a.txt").write_text("a\nc\nd\n")  # unstaged: +2 -1
    (repo / "staged.txt").write_text("s1\ns2\n")
    git(repo, "add", "staged.txt")  # staged add: +2
    (repo / "untracked.txt").write_text("u1\nu2\nu3\n")  # untracked: +3
    os.remove(repo / "gone.txt")  # deleted: -3
    git(repo, "mv", "old_name.txt", "new_name.txt")  # rename
    with (repo / "new_name.txt").open("a") as handle:
        handle.write("extra\n")

    payload = await workspace_changes(repo, scope="uncommitted", base=None)

    assert payload["is_git"] is True
    assert payload["branch"] == "main"
    files = by_path(payload)
    assert files["a.txt"]["status"] == "modified"
    assert (files["a.txt"]["added"], files["a.txt"]["deleted"]) == (2, 1)
    assert files["staged.txt"]["status"] == "added"
    assert files["staged.txt"]["added"] == 2
    assert files["untracked.txt"]["status"] == "untracked"
    assert (files["untracked.txt"]["added"], files["untracked.txt"]["deleted"]) == (3, 0)
    assert files["gone.txt"]["status"] == "deleted"
    assert (files["gone.txt"]["added"], files["gone.txt"]["deleted"]) == (0, 3)
    assert files["new_name.txt"]["status"] == "renamed"
    assert files["new_name.txt"]["added"] == 1
    assert "old_name.txt" not in files
    assert payload["totals"]["files"] == len(payload["files"]) == 5
    assert payload["totals"]["added"] == sum(e["added"] for e in payload["files"])
    assert payload["truncated"] is False


async def test_clean_repo_has_no_changes(repo: Path) -> None:
    payload = await workspace_changes(repo, scope="uncommitted", base=None)
    assert payload["is_git"] is True
    assert payload["files"] == []
    assert payload["totals"] == {"files": 0, "added": 0, "deleted": 0}


async def test_non_git_folder_reports_is_git_false(tmp_path: Path) -> None:
    folder = tmp_path / "plain"
    folder.mkdir()
    payload = await workspace_changes(folder, scope="uncommitted", base=None)
    assert payload == {"is_git": False, "project_path": str(folder)}


async def test_branch_scope_matches_git_numstat_against_merge_base(repo: Path) -> None:
    git(repo, "checkout", "-q", "-b", "feature")
    (repo / "f1.txt").write_text("x\ny\n")
    (repo / "a.txt").write_text("a\nb\nc\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "feature work")
    # main advances after the fork; it must not leak into the branch diff.
    git(repo, "checkout", "-q", "main")
    (repo / "main_only.txt").write_text("m\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "main moves")
    git(repo, "checkout", "-q", "feature")
    (repo / "wip.txt").write_text("not tracked\n")  # untracked stays out of the branch scope

    merge_base = git(repo, "merge-base", "main", "HEAD").strip()
    expected: dict[str, tuple[int, int]] = {}
    for line in git(repo, "diff", "--numstat", merge_base).splitlines():
        added, deleted, path = line.split("\t")
        expected[path] = (int(added), int(deleted))

    for base in (None, "main"):
        payload = await workspace_changes(repo, scope="branch", base=base)
        assert payload["merge_base"] == merge_base
        assert payload["base_ref"] == "main"
        files = by_path(payload)
        assert {p: (e["added"], e["deleted"]) for p, e in files.items()} == expected
        assert "main_only.txt" not in files
        assert "wip.txt" not in files


async def test_invalid_base_is_rejected(repo: Path) -> None:
    for bad in ("does-not-exist", "--output=/tmp/x", "HEAD;rm"):
        with pytest.raises(WorkspaceChangesError) as caught:
            await workspace_changes(repo, scope="branch", base=bad)
        assert caught.value.status == 400


async def test_diff_for_modified_untracked_and_deleted(repo: Path) -> None:
    (repo / "a.txt").write_text("a\nc\n")
    (repo / "fresh.txt").write_text("hello\n")
    os.remove(repo / "gone.txt")

    modified = await workspace_change_diff(repo, scope="uncommitted", base=None, path="a.txt")
    assert modified["status"] == "modified"
    text = modified["diff"]["text"]
    assert "-b" in text.splitlines() and "+c" in text.splitlines()
    assert "diff --git" not in text

    fresh = await workspace_change_diff(repo, scope="uncommitted", base=None, path="fresh.txt")
    assert fresh["status"] == "untracked"
    assert "+hello" in fresh["diff"]["text"].splitlines()

    gone = await workspace_change_diff(repo, scope="uncommitted", base=None, path="gone.txt")
    assert gone["status"] == "deleted"
    assert "-1" in gone["diff"]["text"].splitlines()


async def test_diff_path_outside_change_list_is_404(repo: Path) -> None:
    (repo / "a.txt").write_text("changed\n")
    for bad in ("gone.txt", "../outside.txt", "/etc/passwd", "nope.txt"):
        with pytest.raises(WorkspaceChangesError) as caught:
            await workspace_change_diff(repo, scope="uncommitted", base=None, path=bad)
        assert caught.value.status == 404


async def test_untracked_symlink_is_never_followed(repo: Path, tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET-VALUE\n")
    os.symlink(secret, repo / "link.txt")

    payload = await workspace_changes(repo, scope="uncommitted", base=None)
    assert "TOP-SECRET-VALUE" not in repr(payload)
    if "link.txt" in by_path(payload):
        try:
            diff = await workspace_change_diff(
                repo, scope="uncommitted", base=None, path="link.txt"
            )
        except WorkspaceChangesError:
            return
        assert "TOP-SECRET-VALUE" not in repr(diff)


def _script(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


async def test_repo_configured_commands_are_not_executed(repo: Path, tmp_path: Path) -> None:
    sentinels = {name: tmp_path / f"ran-{name}" for name in ("fsmonitor", "external", "textconv")}
    fsmonitor = _script(tmp_path / "fsmon.sh", f'touch "{sentinels["fsmonitor"]}"\n')
    external = _script(tmp_path / "ext.sh", f'touch "{sentinels["external"]}"\n')
    textconv = _script(tmp_path / "conv.sh", f'touch "{sentinels["textconv"]}"\ncat "$1"\n')
    git(repo, "config", "core.fsmonitor", str(fsmonitor))
    git(repo, "config", "diff.external", str(external))
    git(repo, "config", "diff.evil.textconv", str(textconv))
    (repo / ".gitattributes").write_text("*.txt diff=evil\n")
    (repo / "a.txt").write_text("a\nchanged\n")

    # Prove the sentinels are real: plain git does run each configured command.
    plain_env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run(["git", "status"], cwd=repo, capture_output=True, env=plain_env)
    subprocess.run(["git", "diff", "--ext-diff"], cwd=repo, capture_output=True, env=plain_env)
    subprocess.run(["git", "diff", "--no-ext-diff", "--textconv"], cwd=repo, capture_output=True, env=plain_env)
    for name, sentinel in sentinels.items():
        assert sentinel.exists(), f"plain git did not run the {name} command"
        os.remove(sentinel)

    payload = await workspace_changes(repo, scope="uncommitted", base=None)
    assert "a.txt" in by_path(payload)
    await workspace_change_diff(repo, scope="uncommitted", base=None, path="a.txt")
    await workspace_changes(repo, scope="branch", base="main")

    for name, sentinel in sentinels.items():
        assert not sentinel.exists(), f"the {name} command was executed"


async def test_timeout_returns_504_and_leaves_no_child(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pids = tmp_path / "pids"
    _script(
        bin_dir / "git",
        f'echo $$ >> "{pids}"\nsleep 60 &\necho $! >> "{pids}"\nwait\n',
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(wc, "GIT_TIMEOUT_S", 0.5)

    with pytest.raises(WorkspaceChangesError) as caught:
        await workspace_changes(repo, scope="uncommitted", base=None)
    assert caught.value.status == 504

    recorded = [int(pid) for pid in pids.read_text().split()]
    assert len(recorded) >= 2
    deadline = time.monotonic() + 3
    alive = list(recorded)
    while alive and time.monotonic() < deadline:
        alive = [pid for pid in alive if _is_running(pid)]
        if alive:
            time.sleep(0.05)
    assert alive == []


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); treat it as gone.
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        state = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
        ).stdout.strip()[:1]
    return state not in {"Z", ""}


async def test_file_list_is_capped_and_marked_truncated(repo: Path) -> None:
    bulk = repo / "bulk"
    bulk.mkdir()
    for index in range(wc.MAX_FILES + 5):
        (bulk / f"f{index:04d}.txt").write_text("x\n")
    payload = await workspace_changes(repo, scope="uncommitted", base=None)
    assert payload["truncated"] is True
    assert len(payload["files"]) == wc.MAX_FILES


async def test_diff_is_line_capped(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wc, "MAX_DIFF_LINES", 50)
    (repo / "big.txt").write_text("".join(f"row {i}\n" for i in range(400)))
    result = await workspace_change_diff(repo, scope="uncommitted", base=None, path="big.txt")
    assert result["diff"]["truncated"] is True
    assert len(result["diff"]["text"].splitlines()) <= 60


def test_parse_scope() -> None:
    assert wc.parse_scope(None) == "uncommitted"
    assert wc.parse_scope("branch") == "branch"
    with pytest.raises(WorkspaceChangesError) as caught:
        wc.parse_scope("everything")
    assert caught.value.status == 400

