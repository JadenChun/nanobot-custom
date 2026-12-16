"""Owner-only Git operations for trusted local repositories.

The host supplies authorized paths, authenticated identities and a complete live
writer snapshot. Keep the preview server-side and persist it before submission.
Run these blocking operations off the event loop. A verified result still needs
fresh session scope authorization.
"""

import hashlib
import json
import os
import secrets
import subprocess
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from filelock import FileLock, Timeout

from kohaku.projects.checkout_overlap import Writer, assess_checkout_overlap

WriterSnapshot = Callable[[], Iterable[Writer]]

_NOTICE = (
    "Only committed files at the base commit are checked out. Git refs, objects and "
    "configuration are shared. Coordinate databases, ports and generated outputs. "
    "Review and integrate changes separately. Preserve needed work before manually "
    "removing the worktree and deciding whether to delete its branch. No session "
    "access is granted and no turn starts. A request receipt remains in Git metadata "
    "for recovery. Inspect partial directories and branches manually after failure."
)


class WorktreeError(ValueError):
    """Refused or unverified operation. Inspect partial state before any new request."""


class WorktreeInUseError(WorktreeError):
    """A launch assignment or a live writer still owns the checkout."""


class WorktreeDirtyError(WorktreeError):
    """Uncommitted paths that must be preserved before removal."""

    def __init__(self, path: Path, files: list[str]):
        super().__init__("Commit, move or delete uncommitted files before removing the worktree")
        self.path = str(path)
        paths = sorted(set(files))
        self.files = paths[:50]
        self.total = len(paths)


@dataclass(frozen=True)
class WorktreePreview:
    owner_id: str
    request_id: str
    source_path: Path
    destination_path: Path
    source: Path
    destination: Path
    common_dir: Path
    identity: str
    base_commit: str
    branch: str
    notice: str = _NOTICE

    @property
    def digest(self) -> str:
        payload = json.dumps(asdict(self), default=str, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class VerifiedWorktree:
    root: Path
    branch: str
    base_commit: str


def _git(root: Path, *args: str) -> str:
    # Never inherit a caller's index, repository, worktree or config overrides.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0", GIT_NO_REPLACE_OBJECTS="1")
    result = subprocess.run(
        ["git", "-c", f"core.hooksPath={os.devnull}", "-c", "core.fsmonitor=false", *args],
        cwd=root, env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=120,
    )
    if result.returncode:
        raise WorktreeError(f"Git {args[0]} failed. Inspect repository state before retrying.")
    return os.fsdecode(result.stdout).removesuffix("\n")


def _identity(*paths: Path) -> str:
    parts: list[str] = []
    for path in paths:
        info = path.stat()
        parts.append(f"{path}:{info.st_dev}:{info.st_ino}")
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _checkout(root: Path) -> tuple[Path, Path, str]:
    if Path(_git(root, "rev-parse", "--show-toplevel")).resolve(strict=True) != root:
        raise WorktreeError("Expected an exact checkout root")
    admin = Path(_git(root, "rev-parse", "--absolute-git-dir")).resolve(strict=True)
    common = Path(_git(root, "rev-parse", "--path-format=absolute", "--git-common-dir"))
    return admin, common.resolve(strict=True), _git(root, "rev-parse", "--verify", "HEAD^{commit}")


def _inventory(root: Path) -> dict[Path, list[str]]:
    records = _git(root, "worktree", "list", "--porcelain", "-z")
    result: dict[Path, list[str]] = {}
    for record in records.removesuffix("\0\0").split("\0\0"):
        name, *fields = record.split("\0")
        path = Path(name.removeprefix("worktree "))
        if not name.startswith("worktree ") or not path.is_absolute() or path.resolve() in result:
            raise WorktreeError("Ambiguous Git inventory")
        result[path.resolve()] = fields
    return result


def _inspect(source_path: Path, destination_path: Path) -> tuple[Path, Path, Path, str, str]:
    for path in (source_path, destination_path):
        if not path.is_absolute() or ".." in path.parts or not path.name:
            raise WorktreeError("Expected absolute checkout paths without traversal")
    source = source_path.resolve(strict=True)
    parent = destination_path.parent.resolve(strict=True)
    destination = parent / destination_path.name
    assessment = assess_checkout_overlap(parent, ())
    if assessment.status != "safe" or assessment.git_worktree_root is not None:
        raise WorktreeError("Destination parent must be outside existing checkouts")
    admin, common, base = _checkout(source)
    if destination.is_relative_to(common) or destination.is_relative_to(admin):
        raise WorktreeError("Destination overlaps Git metadata")
    identity = _identity(source, admin, common, parent)
    return source, destination, common, identity, base


def _available(source: Path, destination: Path, branch: str) -> None:
    try:
        destination.lstat()
    except FileNotFoundError:
        pass
    else:
        raise WorktreeError("Destination already exists")
    if (
        not branch or branch.startswith("-")
        or _git(source, "check-ref-format", "--branch", branch) != branch
    ):
        raise WorktreeError("Invalid branch")
    ref = f"refs/heads/{branch}"
    prefix = "refs/heads/" + branch.split("/", 1)[0]
    existing = _git(source, "for-each-ref", "--format=%(refname)", prefix).splitlines()
    if any(ref == old or ref.startswith(old + "/") or old.startswith(ref + "/")
           for old in existing):
        raise WorktreeError("Branch already exists")
    inventory = _inventory(source)
    if source not in inventory:
        raise WorktreeError("Unregistered source")
    for root, fields in inventory.items():
        if (destination.is_relative_to(root) or root.is_relative_to(destination)
                or f"branch {ref}" in fields):
            raise WorktreeError("Destination or branch reserved by another checkout")


def preview_worktree(
    *, owner_id: str, source: Path, destination: Path, branch: str,
) -> WorktreePreview:
    if not owner_id.strip():
        raise WorktreeError("Missing owner")
    state = _inspect(source, destination)
    _available(state[0], state[1], branch)
    return WorktreePreview(owner_id, secrets.token_hex(16), source, destination, *state, branch)


def _authorize(preview: WorktreePreview, actor_id: str, confirmed_digest: str) -> None:
    if not actor_id.strip() or actor_id != preview.owner_id or confirmed_digest != preview.digest:
        raise WorktreeError("Explicit owner confirmation of this preview is required")


def _receipt(preview: WorktreePreview) -> Path:
    return preview.common_dir / f"kohaku-worktree-{preview.digest}"


@contextmanager
def worktree_guard(preview: WorktreePreview) -> Generator[None]:
    """Serialize effects and owner exits, including the claim/receipt crash gap."""
    source, destination, common, identity, _ = _inspect(
        preview.source_path, preview.destination_path
    )
    if (source, destination, common, identity) != (
        preview.source, preview.destination, preview.common_dir, preview.identity
    ):
        raise WorktreeError("Checkout identity changed")
    lock = _receipt(preview).with_suffix(".lock")
    if lock.is_symlink():
        raise WorktreeError("Unsafe worktree lock")
    try:
        with FileLock(str(lock), timeout=0, mode=0o600):
            yield
    except Timeout as exc:
        raise WorktreeError("Worktree operation in progress") from exc


def worktree_receipt_exists(preview: WorktreePreview) -> bool:
    receipt = _receipt(preview)
    if receipt.is_symlink():
        raise WorktreeError("Unsafe worktree receipt")
    return receipt.is_file()


def discard_worktree(preview: WorktreePreview, *, actor_id: str, confirmed_digest: str) -> None:
    """Remove only our unchanged empty reservation. Never remove Git worktrees."""
    _authorize(preview, actor_id, confirmed_digest)
    with worktree_guard(preview):
        destination = preview.destination
        # The recorded parent is the worktree root; guard verifies its identity.
        if (destination.parent != preview.destination_path.parent.resolve(strict=True)
                or destination.is_symlink()):
            raise WorktreeError("Destination outside reserved root")
        if not destination.exists():
            return
        receipt = _receipt(preview)
        if worktree_receipt_exists(preview):
            reserved = receipt.read_text(encoding="ascii").removesuffix(" failed")
            if reserved and reserved != _identity(destination):
                raise WorktreeError("Cannot prove destination ownership")
        # A crash may precede writing the receipt. The confirmed destination and
        # unchanged parent bound cleanup even then; rmdir preserves all contents.
        try:
            destination.rmdir()
        except OSError as exc:
            raise WorktreeError("Only an empty reserved directory can be discarded") from exc


def remove_worktree(
    preview: WorktreePreview, *, actor_id: str, confirmed_digest: str, writers: WriterSnapshot,
) -> Literal["removed", "already_removed"]:
    """Remove our finished, clean linked checkout; keep its branch and committed work."""
    _authorize(preview, actor_id, confirmed_digest)
    try:
        with worktree_guard(preview):
            source, destination = preview.source, preview.destination
            inventory = _inventory(source)
            if not os.path.lexists(destination) and destination not in inventory:
                return "already_removed"
            if (destination == source or destination.is_symlink()
                    or destination.resolve(strict=True) != destination):
                raise WorktreeError("Destination is not the original linked checkout")
            receipt = _receipt(preview)
            if (receipt.is_symlink() or not receipt.is_file()
                    or receipt.read_text(encoding="ascii") != _identity(destination)):
                raise WorktreeError("Cannot prove destination ownership from its receipt")
            fields = inventory.get(destination, [])
            if (f"branch refs/heads/{preview.branch}" not in fields
                    or any(field == "locked" or field.startswith("locked ") for field in fields)):
                raise WorktreeError("Worktree branch or lock does not match the confirmed checkout")
            admin, linked_common, _ = _checkout(destination)
            if linked_common != preview.common_dir or admin.parent != preview.common_dir / "worktrees":
                raise WorktreeError("Destination is not a linked worktree of the original repository")
            for writer in writers():
                if writer.kind == "unknown" or not writer.root:
                    raise WorktreeInUseError("An unverified active writer may use the worktree")
                root = Path(writer.root).expanduser()
                if not root.is_absolute():
                    raise WorktreeInUseError("An active writer has an unverified root")
                root = root.resolve()
                if root.is_relative_to(destination) or destination.is_relative_to(root):
                    raise WorktreeInUseError("An active writer uses the worktree")
            status = _git(destination, "status", "--porcelain=v1", "-z", "--untracked-files=all")
            if status:
                records = iter(status.removesuffix("\0").split("\0"))
                paths: list[str] = []
                for record in records:
                    paths.append(record[3:])
                    if "R" in record[:2] or "C" in record[:2]:
                        paths.append(next(records))
                raise WorktreeDirtyError(destination, paths)
            _git(source, "worktree", "remove", "--", str(destination))
            # The guard still holds the .lock file; unlinking a held lock lets a
            # concurrent caller lock a new inode. Leave it; drop only the receipt.
            if not receipt.is_symlink() and receipt.is_file():
                receipt.unlink(missing_ok=True)
            return "removed"
    except (OSError, UnicodeError, subprocess.SubprocessError) as exc:
        raise WorktreeError("Unable to verify or remove the original worktree") from exc


def create_worktree(
    preview: WorktreePreview, *, actor_id: str, confirmed_digest: str, writers: WriterSnapshot,
    claim_preview: Callable[[], None] | None = None,
) -> VerifiedWorktree:
    _authorize(preview, actor_id, confirmed_digest)
    with worktree_guard(preview):
        return _create_worktree(
            preview, actor_id=actor_id, confirmed_digest=confirmed_digest,
            writers=writers, claim_preview=claim_preview,
        )


def _create_worktree(
    preview: WorktreePreview, *, actor_id: str, confirmed_digest: str, writers: WriterSnapshot,
    claim_preview: Callable[[], None] | None = None,
) -> VerifiedWorktree:
    """Submit once. After any ambiguous outcome use reconcile_worktree, never replay."""
    _authorize(preview, actor_id, confirmed_digest)
    source, destination = preview.source, preview.destination
    active = tuple(writers())
    assessment = assess_checkout_overlap(source, active)
    if assessment.status != "safe" or any(w.kind == "unknown" for w in active):
        raise WorktreeError("Unknown or overlapping source writers")
    for writer in active:
        if not writer.root or not Path(writer.root).expanduser().is_absolute():
            raise WorktreeError("Unverified writer path")
        if destination.is_relative_to(Path(writer.root).expanduser().resolve(strict=True)):
            raise WorktreeError("Destination covered by an active writer")
    current = _inspect(preview.source_path, preview.destination_path)
    if current != (source, destination, preview.common_dir, preview.identity, preview.base_commit):
        raise WorktreeError("Stale checkout, destination or base commit")
    _available(source, destination, preview.branch)
    if claim_preview:
        claim_preview()
    # Per-confirmation exclusive claim survives process loss. mkdir also arbitrates
    # different previews targeting the same path. Git arbitrates branch creation.
    with _receipt(preview).open("x", encoding="ascii") as receipt:
        destination.mkdir(mode=0o700)
        reserved = _identity(destination)
        receipt.write(reserved)
        receipt.flush()
        os.fsync(receipt.fileno())
        # The reservation may have taken time. Check again before Git writes.
        if (_inspect(preview.source_path, preview.destination_path) != current
                or destination.resolve(strict=True) != destination
                or _identity(destination) != reserved
                or any(destination.iterdir())):
            raise WorktreeError("Reservation changed before Git creation")
        try:
            _git(source, "worktree", "add", "--no-track", "-b", preview.branch,
                 "--", str(destination), preview.base_commit)
        except WorktreeError:
            # A definite Git failure must never authorize a later checkout in
            # this empty directory. Lost replies remain reconcilable.
            receipt.write(" failed")
            raise
    return reconcile_worktree(preview, actor_id=actor_id, confirmed_digest=confirmed_digest)


def reconcile_worktree(
    preview: WorktreePreview, *, actor_id: str, confirmed_digest: str,
) -> VerifiedWorktree:
    """Read-only recovery. Never adopt a matching checkout without our reservation."""
    _authorize(preview, actor_id, confirmed_digest)
    source, destination, common, identity, _ = _inspect(
        preview.source_path, preview.destination_path
    )
    if (source, destination, common, identity) != (
        preview.source, preview.destination, preview.common_dir, preview.identity
    ):
        raise WorktreeError("Checkout identity changed")
    receipt = _receipt(preview)
    if (destination.resolve(strict=True) != destination or receipt.is_symlink()
            or receipt.read_text(encoding="ascii") != _identity(destination)):
        raise WorktreeError("Cannot prove destination ownership")
    inventory = _inventory(source)
    fields = inventory.get(destination, [])
    ref = f"refs/heads/{preview.branch}"
    admin, linked_common, base = _checkout(destination)
    if (source not in inventory or f"HEAD {preview.base_commit}" not in fields
            or any(field.startswith(("locked", "prunable")) for field in fields)
            or not (admin / "index").is_file() or (admin / "index.lock").exists()
            or f"branch {ref}" not in fields or linked_common != common
            or admin.parent != common / "worktrees" or base != preview.base_commit
            or _git(destination, "symbolic-ref", "HEAD") != ref):
        raise WorktreeError("Git inventory does not confirm the requested checkout")
    _git(destination, "diff-index", "--cached", "--quiet", base, "--")
    _git(destination, "diff-files", "--quiet", "--")
    return VerifiedWorktree(destination, preview.branch, base)
