"""Discover verified linked Git worktrees of a project checkout.

A chat scoped to a project may write inside that project. Linked worktrees of
the same repository (``git worktree add``) often live elsewhere on disk, so
they count as part of the project only when Git's records agree on both sides:

- ``<project>/.git/worktrees/<name>/gitdir`` names ``<root>/.git``, and
- ``<root>/.git`` is a regular file whose ``gitdir:`` line names that same
  administrative folder inside the project.

The project side is writable by the agent, so it alone proves nothing. The
worktree side lives outside the project; a Sandbox command cannot forge it,
so a worktree only qualifies after something with wider access created it.
"""

from __future__ import annotations

from pathlib import Path

_MAX_WORKTREES = 128
_MAX_POINTER_BYTES = 4096


def _read_pointer(path: Path) -> str | None:
    """Read a small Git pointer file, refusing symlinks and oversized files."""
    try:
        if path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as handle:
            raw = handle.read(_MAX_POINTER_BYTES + 1)
    except OSError:
        return None
    if len(raw) > _MAX_POINTER_BYTES:
        return None
    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        return None
    return text or None


def _resolve_pointer(value: str, base: Path) -> Path | None:
    """Resolve a Git path that may be absolute or relative to ``base``."""
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    try:
        return candidate.resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None


def _verified_root(admin_dir: Path) -> Path | None:
    """Return the worktree root recorded in ``admin_dir`` if it points back."""
    recorded = _read_pointer(admin_dir / "gitdir")
    if recorded is None:
        return None
    dotgit = _resolve_pointer(recorded, admin_dir)
    if dotgit is None or dotgit.name != ".git":
        return None
    root = dotgit.parent
    if not root.is_dir():
        return None
    back = _read_pointer(root / ".git")
    if back is None or not back.startswith("gitdir:"):
        return None
    target = _resolve_pointer(back[len("gitdir:"):].strip(), root)
    if target != admin_dir:
        return None
    return root


def linked_worktree_roots(project: Path) -> tuple[Path, ...]:
    """Return verified linked worktree roots for the main checkout at ``project``.

    Only a main checkout (``.git`` is a real directory) is considered, so a
    project that is itself a linked worktree yields no siblings. Roots equal
    to, inside, or containing the project are left out; the project's own
    write rule already covers anything inside it.
    """
    try:
        project = project.expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return ()
    dotgit = project / ".git"
    admin_parent = dotgit / "worktrees"
    try:
        if dotgit.is_symlink() or not dotgit.is_dir():
            return ()
        if admin_parent.is_symlink() or not admin_parent.is_dir():
            return ()
        entries = sorted(admin_parent.iterdir())
    except OSError:
        return ()
    roots: list[Path] = []
    for entry in entries[:_MAX_WORKTREES]:
        try:
            # The entry itself must be a real folder at its own path: a
            # symlink here could borrow another repository's records.
            if entry.is_symlink() or not entry.is_dir():
                continue
            if entry.resolve(strict=True) != entry:
                continue
        except (OSError, RuntimeError):
            continue
        root = _verified_root(entry)
        if root is None:
            continue
        if root == project or root.is_relative_to(project) or project.is_relative_to(root):
            continue
        if root not in roots:
            roots.append(root)
    return tuple(roots)
