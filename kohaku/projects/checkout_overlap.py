"""Conservative checkout comparisons for a snapshot of active writers."""

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Root = Path | str | None


@dataclass(frozen=True)
class Writer:
    name: str
    root: Root
    kind: Literal["assignment", "helper", "process", "unknown"] = "unknown"
    label: str = ""


@dataclass(frozen=True)
class WriterInventory:
    """Host snapshot. Omitted active assignments are treated as unknown writers."""

    assignments: Mapping[str, Root]
    others: tuple[Writer, ...] = ()
    idle: frozenset[str] = frozenset()
    labels: Mapping[str, str] = field(default_factory=dict[str, str])

    def writers_for(self, siblings: Iterable[str]) -> list[Writer]:
        return [
            Writer(key, self.assignments.get(key), "assignment", self.labels.get(key, ""))
            for key in sorted(siblings) if key not in self.idle
        ] + list(self.others)


@dataclass(frozen=True)
class CheckoutOverlapAssessment:
    status: Literal["safe", "warning", "refused_overlap"]
    canonical_root: Path | None
    git_worktree_root: Path | None
    conflicting_writers: tuple[Writer, ...]
    warnings: tuple[str, ...]
    requires_manual_override: bool
    # Only known, unchanged conflicts can be confirmed by the owner.
    signature: str | None = None


def _roots(root: Root) -> tuple[Path | None, Path | None]:
    if not root:
        return None, None
    try:
        path = Path(root).expanduser().resolve(strict=True)
        if not path.is_dir():
            return None, None
        # A linked worktree has a .git file. Following it to the shared
        # object database would incorrectly merge independent checkouts.
        for parent in (path, *path.parents):
            try:
                (parent / ".git").lstat()
            except FileNotFoundError:
                continue
            return path, parent
        return path, None
    except (OSError, RuntimeError, ValueError):
        return None, None


def assess_checkout_overlap(
    target_root: Root, writers: Iterable[Writer], *, allow_manual_overlap_override: bool = False
) -> CheckoutOverlapAssessment:
    path, git = _roots(target_root)
    conflicts: list[Writer] = []
    warnings: list[str] = []
    identities: list[tuple[str, str, str]] = []
    if path is None:
        warnings.append("Target writable root is unverified")
    for writer in writers:
        other, checkout = _roots(writer.root)
        if (
            path is None
            or other is None
            or path.is_relative_to(other)
            or other.is_relative_to(path)
            or (git is not None and git == checkout)
        ):
            conflicts.append(writer)
            if other is not None:
                identities.append((writer.kind, writer.name, str(other)))
            warnings.append(f"Possible overlap with {writer.label or writer.kind}")
    if not warnings:
        return CheckoutOverlapAssessment("safe", path, git, (), (), False)
    signature = None
    if path is not None and len(identities) == len(conflicts):
        scope = json.dumps([str(path), sorted(identities)])
        signature = hashlib.sha256(scope.encode()).hexdigest()
    if allow_manual_overlap_override and signature:
        warnings.append("Manual override · coordinate writes before editing")
    return CheckoutOverlapAssessment(
        "warning" if allow_manual_overlap_override and signature else "refused_overlap",
        path,
        git,
        tuple(conflicts),
        tuple(warnings),
        True,
        signature,
    )
