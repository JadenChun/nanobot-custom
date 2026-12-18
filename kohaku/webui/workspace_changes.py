"""Read-only git workspace changes for the WebUI Changes tab.

Everything here is observation only: no git command that writes to the repository or
the index is ever run. Git runs with a fixed argv (no shell), inside the session's
project directory, under a timeout, with repo-configured code hooks disabled:

* `core.fsmonitor` and `core.hooksPath` are overridden on the command line;
* external diff drivers and textconv filters are switched off for every diff;
* inherited `GIT_*` variables (external diff, pager, config injection) are dropped.

Repo-local clean/smudge filters declared in `.gitattributes` are the one repo-config
execution path git itself offers no switch for; they only run for repositories whose own
config defines them, which is the same trust the user already extends by opening it.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from kohaku.security.workspace_policy import WorkspaceBoundaryError, resolve_allowed_path
from kohaku.utils.file_edit_events import (
    build_unified_diff_payload,
    limit_unified_diff_lines,
    read_file_snapshot,
)

GIT_TIMEOUT_S = 10.0
MAX_FILES = 500
MAX_DIFF_LINES = 3000
MAX_DIFF_LINE_CHARS = 1200
MAX_DIFF_BYTES = 1024 * 1024
MAX_LIST_BYTES = 16 * 1024 * 1024
MAX_UNTRACKED_COUNT_BYTES = 2 * 1024 * 1024
MAX_BASE_CANDIDATES = 8
_BINARY_SNIFF_BYTES = 8192
_BASE_REF_MAX_CHARS = 200

Scope = Literal["uncommitted", "branch", "history"]
SCOPES: tuple[Scope, ...] = ("uncommitted", "branch", "history")

_STATUS_BY_LETTER = {
    "A": "added",
    "M": "modified",
    "D": "deleted",
    "T": "modified",
    "R": "renamed",
    "C": "added",
    "U": "conflicted",
}


class WorkspaceChangesError(Exception):
    """A request problem the HTTP layer maps straight to a status code."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(slots=True)
class ChangedFile:
    path: str
    status: str
    old_path: str | None = None
    added: int = 0
    deleted: int = 0
    binary: bool = False

    def payload(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "path": self.path,
            "status": self.status,
            "added": self.added,
            "deleted": self.deleted,
            "binary": self.binary,
        }
        if self.old_path is not None:
            data["old_path"] = self.old_path
        return data


def _git_env() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    env.update({
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_PAGER": "cat",
        "LC_ALL": "C",
    })
    return env


_GIT_PREFIX = (
    "git",
    "--no-pager",
    "-c", "core.fsmonitor=false",
    "-c", "core.hooksPath=" + os.devnull,
    "-c", "core.quotepath=off",
)


def _kill_group(proc: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        else:  # pragma: no cover - Windows
            proc.kill()


async def _read_limited(stream: asyncio.StreamReader | None, limit: int) -> tuple[bytes, bool]:
    if stream is None:
        return b"", False
    chunks: list[bytes] = []
    size = 0
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            return b"".join(chunks), False
        size += len(chunk)
        if size > limit:
            keep = limit - (size - len(chunk))
            if keep > 0:
                chunks.append(chunk[:keep])
            return b"".join(chunks), True
        chunks.append(chunk)


@dataclass(slots=True)
class GitResult:
    code: int
    stdout: bytes
    overflow: bool


async def _git(
    cwd: Path,
    *args: str,
    limit: int = MAX_LIST_BYTES,
    timeout: float | None = None,
) -> GitResult:
    """Run one read-only git command; kill its whole process group on timeout or overflow."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *_GIT_PREFIX,
            *args,
            cwd=str(cwd),
            env=_git_env(),
            stdin=subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        return GitResult(127, b"", False)
    effective_timeout = GIT_TIMEOUT_S if timeout is None else timeout
    try:
        async with asyncio.timeout(effective_timeout):
            stdout, overflow = await _read_limited(proc.stdout, limit)
            if overflow:
                _kill_group(proc)
            code = await proc.wait()
    except TimeoutError:
        _kill_group(proc)
        with contextlib.suppress(Exception):
            await proc.wait()
        raise WorkspaceChangesError(504, "git timed out") from None
    except BaseException:
        _kill_group(proc)
        with contextlib.suppress(Exception):
            await proc.wait()
        raise
    return GitResult(code, stdout, overflow)


async def _git_text(cwd: Path, *args: str) -> str | None:
    result = await _git(cwd, *args)
    if result.code != 0 or result.overflow:
        return None
    return result.stdout.decode("utf-8", errors="replace").strip() or None


@dataclass(slots=True)
class RepoInfo:
    root: Path
    repo_name: str
    branch: str | None
    head: str | None
    upstream: str | None
    has_head: bool


async def _repo_info(project: Path) -> RepoInfo | None:
    top = await _git_text(project, "rev-parse", "--show-toplevel")
    if top is None:
        return None
    root = Path(top)
    has_head = (await _git(project, "rev-parse", "--verify", "--quiet", "HEAD^{commit}")).code == 0
    branch = await _git_text(project, "symbolic-ref", "--short", "--quiet", "HEAD")
    head = await _git_text(project, "rev-parse", "--short", "HEAD") if has_head else None
    upstream = (
        await _git_text(project, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}")
        if branch is not None
        else None
    )
    return RepoInfo(
        root=root,
        repo_name=root.name,
        branch=branch,
        head=head,
        upstream=upstream,
        has_head=has_head,
    )


async def _verify_commit(project: Path, ref: str) -> str | None:
    """Return the commit id for *ref*, or None when it is not a commit."""
    if not ref or ref.startswith("-") or len(ref) > _BASE_REF_MAX_CHARS:
        return None
    if any(ch in ref for ch in "\x00\n\r"):
        return None
    return await _git_text(
        project, "rev-parse", "--verify", "--quiet", "--end-of-options", ref + "^{commit}",
    )


async def _base_candidates(project: Path, info: RepoInfo) -> list[str]:
    names: list[str] = []
    if info.upstream:
        names.append(info.upstream)
    origin_head = await _git_text(
        project, "symbolic-ref", "--short", "--quiet", "refs/remotes/origin/HEAD",
    )
    if origin_head:
        names.append(origin_head)
    names.extend(["main", "master", "origin/main", "origin/master", "develop"])
    seen: set[str] = set()
    verified: list[str] = []
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        if await _verify_commit(project, name) is not None:
            verified.append(name)
        if len(verified) >= MAX_BASE_CANDIDATES:
            break
    return verified


def _split_tokens(raw: bytes) -> list[str]:
    parts = raw.decode("utf-8", errors="replace").split("\x00")
    if parts and parts[-1] == "":
        parts.pop()
    return parts


def _parse_name_status(raw: bytes) -> list[ChangedFile]:
    tokens = _split_tokens(raw)
    files: list[ChangedFile] = []
    index = 0
    while index < len(tokens):
        code = tokens[index]
        index += 1
        letter = code[:1]
        if letter in ("R", "C"):
            if index + 1 >= len(tokens):
                break
            old_path, new_path = tokens[index], tokens[index + 1]
            index += 2
            files.append(ChangedFile(
                path=new_path,
                old_path=old_path,
                status=_STATUS_BY_LETTER.get(letter, "modified"),
            ))
        else:
            if index >= len(tokens):
                break
            path = tokens[index]
            index += 1
            files.append(ChangedFile(path=path, status=_STATUS_BY_LETTER.get(letter, "modified")))
    return files


def _parse_numstat(raw: bytes) -> dict[str, tuple[int, int, bool]]:
    tokens = _split_tokens(raw)
    stats: dict[str, tuple[int, int, bool]] = {}
    index = 0
    while index < len(tokens):
        head = tokens[index]
        index += 1
        pieces = head.split("\t", 2)
        if len(pieces) != 3:
            continue
        added_raw, deleted_raw, path = pieces
        if path == "":
            # Rename record: the old and new paths follow as separate tokens.
            if index + 1 >= len(tokens):
                break
            path = tokens[index + 1]
            index += 2
        binary = added_raw == "-" or deleted_raw == "-"
        added = 0 if binary else int(added_raw)
        deleted = 0 if binary else int(deleted_raw)
        stats[path] = (added, deleted, binary)
    return stats


def _count_untracked(path: Path) -> tuple[int, bool]:
    """Return `(added_lines, binary)` for an untracked file without following symlinks."""
    try:
        if path.is_symlink():
            return 1, False
        if not path.is_file():
            return 0, False
        size = path.stat().st_size
        if size > MAX_UNTRACKED_COUNT_BYTES:
            return 0, True
        raw = path.read_bytes()
    except OSError:
        return 0, True
    if b"\x00" in raw[:_BINARY_SNIFF_BYTES]:
        return 0, True
    if not raw:
        return 0, False
    lines = raw.count(b"\n")
    return lines + (0 if raw.endswith(b"\n") else 1), False


@dataclass(slots=True)
class ChangeSet:
    info: RepoInfo
    scope: Scope
    base_ref: str | None
    merge_base: str | None
    base_candidates: list[str]
    files: list[ChangedFile]
    truncated: bool
    revisions: tuple[str, ...]
    commits: list[dict[str, str]]


async def _recent_commits(project: Path, root: Path) -> list[dict[str, str]]:
    # A path filter would omit empty commits and simplify merge history at the root.
    paths = () if project.resolve() == root.resolve() else (".",)
    result = await _git(
        project, "log", "--no-show-signature", "--no-ext-diff", "--no-textconv",
        "-50", "-z", "--format=%H%x00%P%x00%an%x00%aI%x00%s", "HEAD", "--", *paths,
    )
    if result.code or result.overflow:
        raise WorkspaceChangesError(500, "Cannot read the commit history.")
    fields = result.stdout.decode("utf-8", errors="replace").split("\0")
    commits: list[dict[str, str]] = []
    for index in range(0, len(fields) - 1, 5):
        sha, parents, author, date, subject = fields[index:index + 5]
        commits.append({
            "sha": sha, "parent": parents.partition(" ")[0], "author": author[:200],
            "date": date, "subject": subject[:500],
        })
    return commits


async def _empty_tree(project: Path) -> str:
    return await _git_text(project, "hash-object", "-t", "tree", os.devnull) or (
        "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
    )


async def _compute(project: Path, scope: Scope, base: str | None) -> ChangeSet | None:
    info = await _repo_info(project)
    if info is None:
        return None
    candidates = [] if scope == "history" else await _base_candidates(project, info)
    base_ref: str | None = None
    merge_base: str | None = None
    diff_base: str | None
    commits: list[dict[str, str]] = []
    if scope == "history":
        commits = await _recent_commits(project, info.root) if info.has_head else []
        selected = next((item for item in commits if base is None or item["sha"] == base), None)
        if base and not selected:
            raise WorkspaceChangesError(400, "Select a recent commit.")
        diff_base = None
        if selected:
            base_ref = selected["sha"]
            diff_base = selected["parent"] or await _empty_tree(project)
    elif scope == "branch":
        if base is not None:
            if await _verify_commit(project, base) is None:
                raise WorkspaceChangesError(400, "invalid base")
            ordered = [base]
        else:
            ordered = list(candidates)
        for name in ordered:
            found = await _git_text(project, "merge-base", "--end-of-options", name, "HEAD")
            if found is not None:
                base_ref, merge_base = name, found
                break
        if base is not None and merge_base is None:
            raise WorkspaceChangesError(400, "base shares no history with HEAD")
        diff_base = merge_base
    else:
        diff_base = "HEAD" if info.has_head else await _empty_tree(project)

    revisions: tuple[str, ...] = (diff_base,) if diff_base else ()
    if scope == "history" and base_ref:
        revisions += (base_ref,)
    tracked: list[ChangedFile] = []
    if diff_base is not None:
        common = ("diff", "--no-ext-diff", "--no-textconv", "--relative", "-M", "-z")
        status_result = await _git(project, *common, "--name-status", *revisions, "--")
        if status_result.overflow:
            raise WorkspaceChangesError(413, "too many changes")
        if status_result.code != 0:
            raise WorkspaceChangesError(500, "git diff failed")
        numstat_result = await _git(project, *common, "--numstat", *revisions, "--")
        if numstat_result.overflow:
            raise WorkspaceChangesError(413, "too many changes")
        stats = _parse_numstat(numstat_result.stdout) if numstat_result.code == 0 else {}
        tracked = _parse_name_status(status_result.stdout)
        for entry in tracked:
            added, deleted, binary = stats.get(entry.path, (0, 0, False))
            entry.added, entry.deleted, entry.binary = added, deleted, binary

    untracked: list[ChangedFile] = []
    if scope == "uncommitted":
        listed = await _git(project, "ls-files", "--others", "--exclude-standard", "-z")
        if listed.overflow:
            raise WorkspaceChangesError(413, "too many changes")
        if listed.code == 0:
            untracked = [
                ChangedFile(path=path, status="untracked") for path in _split_tokens(listed.stdout)
            ]

    files = sorted([*tracked, *untracked], key=lambda entry: entry.path)
    truncated = len(files) > MAX_FILES
    files = files[:MAX_FILES]
    pending = [entry for entry in files if entry.status == "untracked"]
    if pending:
        counts = await asyncio.to_thread(
            lambda: [_count_untracked(project / entry.path) for entry in pending],
        )
        for entry, (added, binary) in zip(pending, counts, strict=True):
            entry.added, entry.binary = added, binary
    return ChangeSet(
        info=info,
        scope=scope,
        base_ref=base_ref,
        merge_base=merge_base,
        base_candidates=candidates,
        files=files,
        truncated=truncated,
        revisions=revisions,
        commits=commits,
    )


def parse_scope(raw: str | None) -> Scope:
    value = raw or "uncommitted"
    if value == "uncommitted":
        return "uncommitted"
    if value == "history":
        return "history"
    if value == "branch":
        return "branch"
    raise WorkspaceChangesError(400, "invalid scope")


async def workspace_changes(
    project_path: Path, *, scope: Scope = "uncommitted", base: str | None = None,
) -> dict[str, Any]:
    """The change list for the session's workspace; `is_git: false` outside a repository."""
    project = Path(project_path)
    change_set = await _compute(project, scope, base)
    if change_set is None:
        return {"is_git": False, "project_path": str(project)}
    info = change_set.info
    return {
        "is_git": True,
        "scope": scope,
        **({"commits": change_set.commits} if scope == "history" else {}),
        "project_path": str(project),
        "repo_name": info.repo_name,
        "branch": info.branch,
        "head": info.head,
        "upstream": info.upstream,
        "base_ref": change_set.base_ref,
        "merge_base": change_set.merge_base,
        "base_candidates": change_set.base_candidates,
        "files": [entry.payload() for entry in change_set.files],
        "totals": {
            "files": len(change_set.files),
            "added": sum(entry.added for entry in change_set.files),
            "deleted": sum(entry.deleted for entry in change_set.files),
        },
        "truncated": change_set.truncated,
    }


def _safe_workspace_file(project: Path, relative: str) -> Path:
    """Resolve a listed relative path under the project without following a final symlink."""
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise WorkspaceChangesError(404, "file not found")
    try:
        parent = resolve_allowed_path(
            (project / candidate).parent, workspace=project, allowed_root=project,
        )
    except (WorkspaceBoundaryError, OSError, ValueError):
        raise WorkspaceChangesError(404, "file not found") from None
    return parent / candidate.name


def _strip_git_headers(lines: list[str]) -> list[str]:
    for index, line in enumerate(lines):
        if line.startswith("--- ") or line.startswith("@@ "):
            return lines[index:]
    return []


async def workspace_change_diff(
    project_path: Path, *, scope: Scope, base: str | None, path: str,
) -> dict[str, Any]:
    """The unified diff of one file from the change list for *scope*."""
    project = Path(project_path)
    change_set = await _compute(project, scope, base)
    if change_set is None:
        raise WorkspaceChangesError(404, "not a git workspace")
    entry = next((item for item in change_set.files if item.path == path), None)
    if entry is None:
        raise WorkspaceChangesError(404, "file not in the change list")
    target = _safe_workspace_file(project, entry.path)

    base_payload: dict[str, Any] = {
        "path": entry.path,
        "status": entry.status,
        "binary": entry.binary,
    }
    if entry.old_path is not None:
        base_payload["old_path"] = entry.old_path
    if entry.binary:
        return {**base_payload, "diff": None}

    if entry.status == "untracked":
        snapshot = await asyncio.to_thread(_untracked_text, target)
        if snapshot is None:
            return {**base_payload, "binary": True, "diff": None}
        diff = build_unified_diff_payload(
            "",
            snapshot,
            fromfile="/dev/null",
            tofile="b/" + entry.path,
            max_lines=MAX_DIFF_LINES,
            max_line_chars=MAX_DIFF_LINE_CHARS,
        )
        return {**base_payload, "diff": diff}

    if not change_set.revisions:
        return {**base_payload, "diff": None}
    paths = [entry.path] if entry.old_path is None else [entry.old_path, entry.path]
    result = await _git(
        project,
        "--literal-pathspecs", "diff", "--no-ext-diff", "--no-textconv", "--relative", "-M", "-U3",
        *change_set.revisions, "--", *paths,
        limit=MAX_DIFF_BYTES,
    )
    if result.code != 0 and not result.overflow:
        raise WorkspaceChangesError(500, "git diff failed")
    text = result.stdout.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if result.overflow and lines:
        lines.pop()  # the cut-off last line may be partial
    body = _strip_git_headers(lines)
    if not body:
        return {**base_payload, "diff": None}
    limited, truncated = limit_unified_diff_lines(
        body, max_lines=MAX_DIFF_LINES, max_line_chars=MAX_DIFF_LINE_CHARS,
    )
    return {
        **base_payload,
        "diff": {
            "format": "unified",
            "context": 3,
            "truncated": truncated or result.overflow,
            "text": "\n".join(limited),
        },
    }


def _untracked_text(path: Path) -> str | None:
    """Text of an untracked file (a symlink contributes its target), or None when unreadable."""
    try:
        if path.is_symlink():
            return os.readlink(path) + "\n"
    except OSError:
        return None
    snapshot = read_file_snapshot(path)
    if not snapshot.countable or snapshot.text is None:
        return None
    return snapshot.text
