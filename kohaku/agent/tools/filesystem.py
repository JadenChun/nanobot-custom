"""File system tools: read, write, edit, list."""

# pyright: reportPrivateUsage=false, reportUnusedFunction=false

import asyncio
import contextvars
import difflib
import hashlib
import mimetypes
import os
import stat
import tempfile
from collections.abc import AsyncGenerator, Callable
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, cast

from kohaku.agent.tools.base import Tool, ToolDenialKind, ToolResult, tool_parameters
from kohaku.agent.tools.context import ToolContext
from kohaku.agent.tools.file_state import FileStates, _hash_file, current_file_states
from kohaku.agent.tools.filesystem_effect import (
    FilesystemEffectAttempt,
    FilesystemEffectCancelled,
)
from kohaku.agent.tools.path_utils import resolve_workspace_path
from kohaku.agent.tools.schema import (
    BooleanSchema,
    IntegerSchema,
    StringSchema,
    tool_parameters_schema,
)
from kohaku.config_base import Base
from kohaku.context_repo.policy import FolderAccessNeededError
from kohaku.security.workspace_access import current_tool_workspace
from kohaku.security.workspace_policy import WorkspaceBoundaryError
from kohaku.utils.helpers import build_image_content_blocks, detect_image_mime

if TYPE_CHECKING:
    from collections.abc import Iterable

    from kohaku.agent.tools.read_provenance import FilesystemReadReceipt
    from kohaku.agent.turn import ToolOutcome
    from kohaku.agent.write_guard import FileLockRegistry, WriteScope
    from kohaku.context_repo.policy import ResourceAccessPolicy
    from kohaku.security.workspace_access import ToolWorkspace
    from kohaku.session.artifact import ArtifactDescriptor, ToolOutputArtifactOrigin
    from kohaku.session.artifact_reader import ArtifactReader
    from kohaku.session.artifact_store import ArtifactBlobTransaction, PrivateArtifactStore
    from kohaku.session.source_store import ArtifactSourceLocation, SourceSnapshot


class _ArtifactWorkspaceResolver(Protocol):
    def __call__(
        self, workspace: Path | None, /, *,
        restrict_to_workspace: bool, sandbox_restricts_workspace: bool,
    ) -> "ToolWorkspace": ...


def _resolve_path(
    path: str,
    workspace: Path | None = None,
    allowed_dir: Path | None = None,
    extra_allowed_dirs: list[Path] | None = None,
    extra_allowed_files: list[Path] | None = None,
    *,
    include_media_dir: bool = False,
) -> Path:
    """Translate the fork's container alias before upstream containment checks."""
    if workspace is not None:
        if path == "/workspace":
            path = str(workspace)
        elif path.startswith("/workspace/"):
            path = str(workspace / path[len("/workspace/"):])
    return resolve_workspace_path(
        path, workspace, allowed_dir, extra_allowed_dirs, extra_allowed_files,
        include_media_dir=include_media_dir,
    )


class FileToolsConfig(Base):
    """Filesystem tools configuration."""

    enable: bool = True  # built-in file tools on by default


# Bind the resolved target and, for an assessed edit, the before/after byte digests.
EditContentBinding = tuple[str | None, str]
_AssessedWrite = tuple[Path | None, EditContentBinding | None]
_assessed_write_var: contextvars.ContextVar[_AssessedWrite] = contextvars.ContextVar(
    "nanobot_assessed_write", default=(None, None),
)


def set_assessed_write_target(
    target: Path | None, edit: EditContentBinding | None = None,
) -> contextvars.Token[_AssessedWrite]:
    """Bind the server-assessed write to this tool invocation."""
    return _assessed_write_var.set((target, edit))


def reset_assessed_write_target(token: contextvars.Token[_AssessedWrite]) -> None:
    """Restore the previous write binding."""
    _assessed_write_var.reset(token)


def current_assessed_write_target() -> Path | None:
    """Return the server-resolved target for the current tool execution."""
    return _assessed_write_var.get()[0]


class _FsTool(Tool):
    """Shared base for filesystem tools — common init and path resolution."""

    config_key = "file"

    @classmethod
    def config_cls(cls):
        return FileToolsConfig

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return ctx.config.file.enable

    def __init__(
        self,
        workspace: Path | None = None,
        allowed_dir: Path | None = None,
        extra_allowed_dirs: list[Path] | None = None,
        extra_read_allowed_dirs: list[Path] | None = None,
        extra_write_allowed_dirs: list[Path] | None = None,
        extra_write_allowed_files: list[Path] | None = None,
        file_states: FileStates | None = None,
        restrict_to_workspace: bool | None = None,
        sandbox_restricts_workspace: bool = False,
        extra_read_allowed_files: list[Path] | None = None,
        resource_policy: "ResourceAccessPolicy | None" = None,
        lock_registry: "FileLockRegistry | None" = None,
        lock_owner: str | None = None,
        allowed_write_scope: "Iterable[WriteScope] | None" = None,
    ):
        self._resource_policy = resource_policy
        self._lock_registry = lock_registry
        self._lock_owner = lock_owner or "agent:unknown"
        self._allowed_write_scope: "tuple[WriteScope, ...]" = tuple(allowed_write_scope or ())
        self._lock_owner_var = contextvars.ContextVar(f"{type(self).__name__}_owner", default=self._lock_owner)
        self._workspace = workspace
        self._allowed_dir = allowed_dir
        # Legacy alias: extra_allowed_dirs is read-only. Write-capable tools
        # must opt in via extra_write_allowed_dirs.
        self._extra_read_allowed_dirs = [
            *(extra_allowed_dirs or []),
            *(extra_read_allowed_dirs or []),
        ]
        self._extra_read_allowed_files = list(extra_read_allowed_files or [])
        self._extra_write_allowed_dirs = list(extra_write_allowed_dirs or [])
        if resource_policy is not None:
            self._extra_write_allowed_dirs.extend(resource_policy.extra_write_dirs())
        self._extra_write_allowed_files = list(extra_write_allowed_files or [])
        self._restrict_to_workspace = (
            bool(restrict_to_workspace)
            if restrict_to_workspace is not None
            else allowed_dir is not None
        )
        self._sandbox_restricts_workspace = sandbox_restricts_workspace
        # Explicit state is used by isolated runners like Dream/subagents.
        # Main AgentLoop tools leave this unset and resolve state from the
        # current async task, which keeps shared tool instances session-safe.
        self._explicit_file_states = file_states
        self._fallback_file_states = FileStates()

    def _record_touch(self, path: Path) -> None:
        if self._resource_policy:
            self._resource_policy.record_touch(path)

    def _is_hidden(self, path: Path) -> bool:
        return bool(self._resource_policy and self._resource_policy.is_hidden(path))

    def set_lock_owner(self, owner: str) -> None:
        self._lock_owner = owner
        self._lock_owner_var.set(owner)

    @asynccontextmanager
    async def execution_owner_scope(self, owner: str) -> AsyncGenerator[None]:
        """Scope the caller's lock identity to the current asynchronous task."""
        token = self._lock_owner_var.set(owner)
        try:
            yield
        finally:
            self._lock_owner_var.reset(token)

    async def execute_with_context(self, context: Any, **kwargs: Any) -> Any:
        """Use the current turn's lock owner without mutating shared tool state."""
        owner = context.lock_owner or self._lock_owner
        token = self._lock_owner_var.set(owner)
        try:
            return await self.execute(**kwargs)
        finally:
            self._lock_owner_var.reset(token)

    def _write_scope_error(self, path: Path) -> str | None:
        if not self._allowed_write_scope:
            return None
        if any(scope.allows(path) for scope in self._allowed_write_scope):
            return None
        allowed = ", ".join(scope.describe() for scope in self._allowed_write_scope)
        return f"Error: Path {path} is outside the declared write scope. Allowed targets: {allowed}"

    async def _acquire_lock(self, path: Path) -> str | None:
        if self._lock_registry is None:
            return None
        lock_owner = self._lock_owner_var.get()
        owner = await self._lock_registry.acquire(path, lock_owner)
        if owner is None:
            return None
        return f"Error: File is currently locked for editing by {owner}: {path}"

    async def _release_lock(self, path: Path) -> None:
        if self._lock_registry is None:
            return
        await self._lock_registry.release(path, self._lock_owner_var.get())

    @asynccontextmanager
    async def _mutation_guard(self, path: Path):
        error = await self._acquire_lock(path)
        if error:
            raise PermissionError(error)
        try:
            yield
        finally:
            await self._release_lock(path)

    @classmethod
    def create(cls, ctx: ToolContext) -> Self:
        from kohaku.agent.skills import BUILTIN_SKILLS_DIR

        agent_workspace = Path(ctx.workspace)
        resolved_agent_workspace = agent_workspace.expanduser().resolve(strict=False)
        restrict = (
            ctx.config.restrict_to_workspace
            or ctx.config.exec.sandbox
        )
        sandbox_restricts = bool(ctx.config.exec.sandbox)
        allowed_dir = agent_workspace if restrict else None
        # Agent-owned skills stay available from project scopes. History is a narrower
        # capability: expose only the append-only log, not the surrounding memory directory.
        return cls(
            workspace=agent_workspace,
            allowed_dir=allowed_dir,
            extra_read_allowed_dirs=[BUILTIN_SKILLS_DIR, resolved_agent_workspace / "skills",
                                     *(ctx.fork_dependencies.resource_policy.extra_read_dirs()
                                       if ctx.fork_dependencies else [])],
            resource_policy=ctx.fork_dependencies.resource_policy if ctx.fork_dependencies else None,
            lock_registry=ctx.fork_dependencies.file_locks if ctx.fork_dependencies else None,
            extra_read_allowed_files=[resolved_agent_workspace / "memory" / "history.jsonl"],
            file_states=ctx.file_state_store,
            restrict_to_workspace=ctx.config.restrict_to_workspace,
            sandbox_restricts_workspace=sandbox_restricts,
        )

    @property
    def _file_states(self) -> FileStates:
        if self._explicit_file_states is not None:
            return self._explicit_file_states
        return current_file_states(self._fallback_file_states)

    @property
    def resource_policy(self) -> "ResourceAccessPolicy | None":
        """Expose the shared resource decision owner to first-party adapters."""
        return self._resource_policy

    def _effective_allowed_root(self, access_allowed_root: Path | None) -> Path | None:
        if self._resource_policy is not None and self._resource_policy.managed_mode:
            # In managed mode the shared resource policy checks the final,
            # symlink-resolved path against every current grant.  A focus-only
            # resolver would incorrectly hide other authorized roots.
            return None
        if self._allowed_dir is None or self._workspace is None:
            return access_allowed_root
        try:
            allowed_dir = Path(self._allowed_dir).expanduser().resolve(strict=False)
            workspace = Path(self._workspace).expanduser().resolve(strict=False)
        except (OSError, RuntimeError, TypeError, ValueError):
            return access_allowed_root if access_allowed_root is not None else self._allowed_dir
        if allowed_dir == workspace:
            return access_allowed_root
        return allowed_dir

    def _resolve_with_extra(
        self,
        path: str,
        extra_allowed_dirs: list[Path] | None,
        extra_allowed_files: list[Path] | None,
        *,
        include_media_dir: bool,
        extra_files_require_allowed_root: bool = False,
    ) -> Path:
        access = current_tool_workspace(
            self._workspace,
            restrict_to_workspace=self._restrict_to_workspace,
            sandbox_restricts_workspace=self._sandbox_restricts_workspace,
        )
        allowed_root = self._effective_allowed_root(access.allowed_root)
        if extra_files_require_allowed_root and allowed_root is None:
            extra_allowed_files = None
        if self._resource_policy is not None and self._resource_policy.managed_mode:
            extra_allowed_dirs = None
            extra_allowed_files = None
        return _resolve_path(
            path,
            access.project_path,
            allowed_root,
            extra_allowed_dirs,
            extra_allowed_files,
            include_media_dir=include_media_dir,
        )

    def _resolve_read(self, path: str) -> Path:
        if self._resource_policy is not None:
            self._resource_policy.validate_current_workspace_identity()
        plugin_skill_dirs: list[Path] = []
        if self._workspace is not None:
            from kohaku.agent.plugins import enabled_agent_plugin_skill_dirs

            try:
                access = current_tool_workspace(
                    self._workspace,
                    restrict_to_workspace=self._restrict_to_workspace,
                    sandbox_restricts_workspace=self._sandbox_restricts_workspace,
                )
                if self._effective_allowed_root(access.allowed_root) is not None:
                    candidate = Path(path).expanduser()
                    if not candidate.is_absolute() and access.project_path is not None:
                        candidate = access.project_path / candidate
                    plugin_skill_dirs = list(
                        enabled_agent_plugin_skill_dirs(
                            Path(self._workspace),
                            requested_path=candidate.resolve(strict=False),
                        )
                    )
            except (OSError, RuntimeError):
                pass
        extra_read_roots = [*self._extra_read_allowed_dirs, *plugin_skill_dirs]
        try:
            resolved = self._resolve_with_extra(
                path,
                extra_read_roots,
                self._extra_read_allowed_files,
                include_media_dir=True,
                extra_files_require_allowed_root=True,
            )
        except WorkspaceBoundaryError as boundary:
            self._reclassify_workspace_boundary(
                boundary,
                path,
                "read",
                target_kind=(
                    "directory" if self.name in {
                        "list_dir", "find_files", "grep_files", "search_files",
                    }
                    else "file"
                ),
                extra_read_roots=extra_read_roots,
                extra_read_files=self._extra_read_allowed_files,
            )
            raise
        if _is_blocked(resolved):
            raise PermissionError("Access to protected credential filename is blocked")
        from kohaku.agent.tools.context import current_request_context
        from kohaku.agent.tools.path_utils import current_media_read_root
        from kohaku.utils.artifacts import session_artifact_path_allowed

        media_root = current_media_read_root()
        request = current_request_context()
        allow_session_dir = self.name in {
            "list_dir", "find_files", "grep_files", "search_files",
        }
        if not session_artifact_path_allowed(
            resolved,
            media_root=media_root,
            session_key=request.session_key if request is not None else None,
            allow_session_dir=allow_session_dir,
        ):
            raise PermissionError("Access to another chat's session artifacts is blocked")
        if self._resource_policy:
            self._resource_policy.validate_path(
                resolved,
                "read",
                extra_read_roots=[
                    *self._extra_read_allowed_dirs, *plugin_skill_dirs,
                    media_root,
                ],
                extra_read_files=self._extra_read_allowed_files,
                target_kind=(
                    "directory" if allow_session_dir
                    else "file"
                ),
            )
        return resolved


    def _resolve_write(self, path: str) -> Path:
        if self._resource_policy is not None:
            self._resource_policy.validate_current_workspace_identity()
        try:
            resolved = self._resolve_with_extra(
                path,
                self._extra_write_allowed_dirs,
                self._extra_write_allowed_files,
                include_media_dir=False,
            )
        except WorkspaceBoundaryError as boundary:
            self._reclassify_workspace_boundary(
                boundary,
                path,
                "edit" if self.name == "edit_file" else "write",
                target_kind="file",
            )
            raise

        if _is_blocked(resolved):
            raise PermissionError("Access to protected credential filename is blocked")
        if self._resource_policy:
            self._resource_policy.validate_path(
                resolved,
                "edit" if self.name == "edit_file" else "write",
                target_kind="file",
            )
        scope_error = self._write_scope_error(resolved)
        if scope_error:
            raise PermissionError(scope_error)
        assessed = current_assessed_write_target()
        if assessed is not None and resolved != assessed:
            raise PermissionError(
                "write target changed before execution: "
                f"{path}. Retry the request so the new target can be assessed."
            )
        return resolved

    def _reclassify_workspace_boundary(
        self,
        boundary: WorkspaceBoundaryError,
        path: str,
        action: str,
        *,
        target_kind: Literal["directory", "file"],
        extra_read_roots: list[Path] | None = None,
        extra_read_files: list[Path] | None = None,
    ) -> None:
        """Let the actual policy emit a typed need without bypassing path guards."""
        policy = self._resource_policy
        if policy is None:
            raise boundary
        access = current_tool_workspace(
            self._workspace,
            restrict_to_workspace=self._restrict_to_workspace,
            sandbox_restricts_workspace=self._sandbox_restricts_workspace,
        )
        try:
            candidate = _resolve_path(path, access.project_path or self._workspace)
        except (OSError, RuntimeError, TypeError, ValueError):
            raise boundary
        if _is_blocked(candidate):
            raise boundary
        if action in {"write", "edit"}:
            scope_error = self._write_scope_error(candidate)
            if scope_error:
                raise PermissionError(scope_error)
        policy.validate_path(
            candidate,
            action,
            extra_read_roots=extra_read_roots or (),
            extra_read_files=extra_read_files or (),
            target_kind=target_kind,
        )
        raise boundary

    def resolve_read_path(self, path: str) -> Path:
        """Resolve a read request through the filesystem owner's existing policy."""
        return self._resolve_read(path)

    def resolve_write_path(self, path: str) -> Path:
        """Resolve a write request through the filesystem owner's existing policy."""
        return self._resolve_write(path)

    def write_refusal(self, path: str) -> "str | ToolOutcome | None":
        """Report a denied write without entering the mutation path."""
        try:
            self.resolve_write_path(path)
        except FolderAccessNeededError as error:
            return self._folder_access_result(error)
        except WorkspaceBoundaryError as error:
            return ToolResult.error(f"Error: {error}")
        except PermissionError as error:
            from kohaku.agent.turn import ToolOutcome

            return ToolOutcome(
                ToolResult.error(f"Error: {error}"),
                "tool_error",
                recovery_kind=ToolDenialKind.WRITE_PERMISSION,
            )
        except (OSError, ValueError) as error:
            return ToolResult.error(f"Error: {error}")
        return None

    def _folder_access_result(self, error: FolderAccessNeededError) -> "str | ToolOutcome":
        if self._resource_policy is None:
            return ToolResult.error("Error: file access is unavailable")
        from kohaku.agent.tools.workspace import folder_access_outcome

        return folder_access_outcome(error, self._resource_policy)

    def _resolve(self, path: str, action: str = "read") -> Path:
        resolved = self._resolve_read(path)
        if self._resource_policy and action != "read":
            self._resource_policy.validate_path(resolved, action)
        return resolved

    def _display_workspace(self) -> Path | None:
        return current_tool_workspace(self._workspace).project_path


# ---------------------------------------------------------------------------
# read_file
# ---------------------------------------------------------------------------


_BLOCKED_DEVICE_PATHS = frozenset({
    "/dev/zero", "/dev/random", "/dev/urandom", "/dev/full",
    "/dev/stdin", "/dev/stdout", "/dev/stderr",
    "/dev/tty", "/dev/console",
    "/dev/fd/0", "/dev/fd/1", "/dev/fd/2",
})


def _is_blocked_device(path: str | Path) -> bool:
    """Check if path is a blocked device that could hang or produce infinite output."""
    import re
    raw = str(path)

    # Resolve symlinks to check the actual target
    try:
        resolved = str(Path(raw).resolve())
    except (OSError, ValueError):
        resolved = raw

    if raw in _BLOCKED_DEVICE_PATHS or resolved in _BLOCKED_DEVICE_PATHS:
        return True
    if re.match(r"/proc/\d+/fd/[012]$", raw) or re.match(r"/proc/self/fd/[012]$", raw):
        return True
    if re.match(r"/proc/\d+/fd/[012]$", resolved) or re.match(r"/proc/self/fd/[012]$", resolved):
        return True

    # Check if resolved path starts with /dev/ (covers symlinks to devices)
    if resolved.startswith("/dev/"):
        return True
    return False


def _skill_rel_parts(
    path: str,
    workspace: Path | None,
) -> tuple[tuple[str, ...] | None, bool]:
    """Return ``(parts_under_skills, is_relative)`` for a skill path, or ``(None, False)``."""
    requested = Path(path).expanduser()
    if not requested.is_absolute():
        parts = requested.parts
        if len(parts) >= 2 and parts[0] == "skills":
            return parts[1:], True
        return None, False
    if workspace is None:
        return None, False
    workspace_skills = workspace.expanduser().resolve(strict=False) / "skills"
    try:
        resolved = requested.resolve(strict=False)
        rel = resolved.relative_to(workspace_skills)
    except (OSError, RuntimeError, ValueError):
        return None, False
    if not rel.parts:
        return None, False
    return rel.parts, False


def _builtin_skill_read_path(
    path: str,
    workspace: Path | None = None,
    resource_policy: Any | None = None,
) -> Path | None:
    """Return the bundled body when the loader selected the bundled source.

    A selected project may contain its own ``skills/<name>/SKILL.md``. The
    summary labels the bundled entry as ``skills/<name>/SKILL.md``, so the read
    must follow the same source identity instead of a same-path project file.
    Absolute paths under ``<agent_workspace>/skills/<name>/...`` also fall back
    to the bundled body when the active skill source is ``builtin``.
    """
    from kohaku.agent.skills import BUILTIN_SKILLS_DIR, SkillsLoader

    rel_parts, _is_relative = _skill_rel_parts(path, workspace)
    if not rel_parts:
        return None
    root = BUILTIN_SKILLS_DIR.resolve()
    candidate = (root / Path(*rel_parts)).resolve()
    if candidate != root and root not in candidate.parents:
        return None
    if not candidate.is_file():
        return None
    if workspace is None:
        return candidate
    loader = SkillsLoader(workspace, resource_policy=resource_policy)
    entry = next(
        (
            item
            for item in loader.list_skills(filter_unavailable=False)
            if item["name"] == rel_parts[0]
        ),
        None,
    )
    if entry is None or entry.get("source") != "builtin":
        return None
    return candidate


def _workspace_skill_read_path(
    path: str,
    workspace: Path | None = None,
    resource_policy: Any | None = None,
) -> Path | None:
    """Return an agent-home skill file for relative ``skills/<name>/...`` reads."""
    if workspace is None:
        return None
    from kohaku.agent.skills import SkillsLoader

    rel_parts, is_relative = _skill_rel_parts(path, workspace)
    if not is_relative or not rel_parts:
        return None
    root = workspace.expanduser().resolve(strict=False) / "skills"
    candidate = (root / Path(*rel_parts)).resolve(strict=False)
    if candidate != root and root not in candidate.parents:
        return None
    if not candidate.is_file():
        return None
    loader = SkillsLoader(workspace, resource_policy=resource_policy)
    entry = next(
        (
            item
            for item in loader.list_skills(filter_unavailable=False)
            if item["name"] == rel_parts[0]
        ),
        None,
    )
    if entry is None or entry.get("source") != "workspace":
        return None
    return candidate


@tool_parameters(
    tool_parameters_schema(
        path=StringSchema("The file path to read"),
        offset=IntegerSchema(
            description="1-based text or extracted-document line (default 1)",
            minimum=1,
        ),
        limit=IntegerSchema(
            description="Maximum lines to return (default 2000)",
            minimum=1,
        ),
        pages=StringSchema("PDF page number or range, e.g. '7' or '1-5' (max 20 pages)"),
        force=BooleanSchema(
            description="Return an unchanged range again",
            default=False,
        ),
        required=["path"],
    )
)
class ReadFileTool(_FsTool):
    """Read file contents with optional line-based pagination."""

    if TYPE_CHECKING:
        @property
        def parameters(self) -> dict[str, Any]:
            ...

    _scopes = {"core", "subagent", "memory"}

    _MAX_CHARS = 128_000
    _MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024
    _DEFAULT_LIMIT = 2000
    _MAX_PDF_PAGES = 20

    @property
    def name(self) -> str:
        return "read_file"

    @property
    def description(self) -> str:
        return (
            "Read text, images, PDFs, and Office documents by path. "
            "Text is line-numbered; use offset/limit or pages for targeted ranges."
        )

    @property
    def read_only(self) -> bool:
        return True

    def collect_artifact_policy_roots(
        self, *,
        select_path_items: Callable[[], Callable[[object], tuple[Path, ...]]],
        select_workspace_access: Callable[[], _ArtifactWorkspaceResolver],
    ) -> tuple[Path, ...]:
        """Observe current root metadata with the caller's original late-bound helpers."""
        roots: list[Path] = []
        for name in ("_workspace", "_allowed_dir"):
            value = getattr(self, name, None)
            if isinstance(value, Path):
                roots.append(value)
        roots.extend(select_path_items()(getattr(self, "_extra_read_allowed_dirs", ())))
        roots.extend(select_path_items()(getattr(self, "_extra_write_allowed_dirs", ())))
        roots.extend(select_path_items()(getattr(self, "_extra_read_allowed_files", ())))
        policy = self._resource_policy
        if policy is not None:
            roots.extend(policy.extra_read_dirs())
            roots.extend(policy.extra_write_dirs())
            manager = policy.context_manager
            roots.extend(path for path in (target.path for target in manager.target_repos())
                         if path is not None)
        access = select_workspace_access()(
            self._workspace,
            restrict_to_workspace=self._restrict_to_workspace,
            sandbox_restricts_workspace=self._sandbox_restricts_workspace,
        )
        if access.project_path is not None:
            roots.append(access.project_path)
        if access.allowed_root is not None:
            roots.append(access.allowed_root)
        return tuple(roots)

    @staticmethod
    def validate_artifact_private_location(
        *,
        reader: "ArtifactReader",
        source_location: "ArtifactSourceLocation",
        select_workspace_access: Callable[[], _ArtifactWorkspaceResolver],
        media_root: Callable[[], Path],
        validation_error: Callable[[str], Exception],
    ) -> None:
        """Reject readable private locations; return no read or write authority."""
        access = select_workspace_access()(reader.read_file._workspace,
            restrict_to_workspace=reader.read_file._restrict_to_workspace,
            sandbox_restricts_workspace=reader.read_file._sandbox_restricts_workspace)
        roots = [source_location.workspace.resolve(), media_root().resolve(),
                 *[root.resolve() for root in reader.read_file._extra_read_allowed_dirs]]
        if reader.read_file._workspace is not None:
            roots.append(reader.read_file._workspace.resolve())
        if reader.read_file._resource_policy is not None:
            roots.extend(root.resolve() for root in reader.read_file._resource_policy.extra_read_dirs())
        if any(reader.store.root == root or reader.store.root.is_relative_to(root) for root in roots):
            raise validation_error('Artifact store must be outside readable roots')
        if access.project_path is not None:
            root = access.project_path.resolve()
            if reader.store.root == root or reader.store.root.is_relative_to(root):
                raise validation_error('Artifact store is inside the active project')
        if any(path.resolve().is_relative_to(reader.store.root)
               for path in reader.read_file._extra_read_allowed_files):
            raise validation_error('Artifact store has a public file allowlist')

    def revalidate_artifact_source(self, receipt: "FilesystemReadReceipt") -> None:
        """Recheck an attested source against current policy without reading text."""
        from kohaku.agent.tools.read_provenance import revalidate_read_receipt

        access = current_tool_workspace(
            self._workspace,
            restrict_to_workspace=self._restrict_to_workspace,
            sandbox_restricts_workspace=self._sandbox_restricts_workspace,
        )
        revalidate_read_receipt(
            receipt,
            workspace=access.project_path,
            policy=self._resource_policy,
            resolve_read=self._resolve_read,
        )

    def verify_artifact_evidence(
        self,
        descriptor: "ArtifactDescriptor",
        snapshot: "SourceSnapshot",
        blobs: "ArtifactBlobTransaction",
        *,
        store: "PrivateArtifactStore",
    ) -> "FilesystemReadReceipt | ToolOutputArtifactOrigin":
        """Verify published evidence under held transactions; never grant a read."""
        from kohaku.session.artifact_verification import verify_published_artifact

        access = current_tool_workspace(
            self._workspace,
            restrict_to_workspace=self._restrict_to_workspace,
            sandbox_restricts_workspace=self._sandbox_restricts_workspace,
        )
        return verify_published_artifact(
            descriptor,
            snapshot,
            blobs,
            store=store,
            workspace=access.project_path,
            policy=self._resource_policy,
            resolve_read=self._resolve_read,
        )

    async def execute(self, path: str | None = None, offset: int = 1,
                      limit: int | None = None, pages: str | None = None,
                      force: bool = False, **kwargs: Any) -> Any:
        return await self._execute_read(path, offset, limit, pages, force)

    async def execute_with_context(self, context: Any, **kwargs: Any) -> Any:
        return await self._execute_read(**kwargs, _attest=True)

    async def _execute_read(
        self,
        path: str | None = None,
        offset: int = 1,
        limit: int | None = None,
        pages: str | None = None,
        force: bool = False,
        _attest: bool = False,
        **kwargs: Any,
    ) -> Any:
        stack = ExitStack()
        qualified = None
        locator = None
        try:
            if not path:
                return ToolResult.error("Error reading file: Unknown path")

            # Device path blacklist
            if _is_blocked_device(path):
                return ToolResult.error(f"Error: Reading {path} is blocked (device path that could hang or produce infinite output).")

            fp = self._resolve_read(path)
            is_abs_request = Path(path).expanduser().is_absolute()
            builtin_skill = _builtin_skill_read_path(
                path,
                self._workspace,
                self._resource_policy,
            )
            if (
                builtin_skill is not None
                and (not is_abs_request or not fp.exists())
                and (self._workspace is not None or not fp.exists())
            ):
                fp = builtin_skill
            elif not is_abs_request:
                workspace_skill = _workspace_skill_read_path(
                    path,
                    self._workspace,
                    self._resource_policy,
                )
                if workspace_skill is not None:
                    fp = self._resolve_read(str(workspace_skill))
            if _is_blocked_device(fp):
                return ToolResult.error(f"Error: Reading {fp} is blocked (device path that could hang or produce infinite output).")
            if not fp.exists():
                return ToolResult.error(f"Error: File not found: {path}")
            if not fp.is_file():
                return ToolResult.error(f"Error: Not a file: {path}")

            file_size = fp.stat().st_size
            if file_size > self._MAX_FILE_SIZE_BYTES:
                size_mib = file_size / (1024 * 1024)
                max_mib = self._MAX_FILE_SIZE_BYTES // (1024 * 1024)
                return ToolResult.error(
                    f"Error: File too large to read ({size_mib:.1f} MiB). "
                    f"Maximum is {max_mib} MiB."
                )

            # PDF support
            if fp.suffix.lower() == ".pdf":
                return self._read_pdf(fp, pages)

            # Office document support
            if fp.suffix.lower() in {".docx", ".xlsx", ".pptx"}:
                return self._read_office_doc(fp, offset, limit)

            raw = fp.read_bytes()
            if not raw:
                return f"(Empty file: {path})"

            mime = detect_image_mime(raw) or mimetypes.guess_type(path)[0]
            if mime and mime.startswith("image/"):
                return build_image_content_blocks(raw, mime, str(fp), f"(Image file: {path})")

            # Read dedup: same path + offset + limit + unchanged mtime → stub
            # Always check for external modifications before dedup
            entry = self._file_states.get(fp)
            try:
                current_mtime = os.path.getmtime(fp)
            except OSError:
                current_mtime = 0.0
            if (
                not force
                and entry
                and entry.can_dedup
                and entry.offset == offset
                and entry.limit == limit
            ):
                if current_mtime != entry.mtime:
                    # File was modified externally - force full read and mark as not dedupable
                    entry.can_dedup = False
                    self._file_states.record_read(fp, offset=offset, limit=limit)  # Update state with new mtime
                    # Continue to read full content (don't return dedup message)
                else:
                    # File unchanged - return dedup message
                    # But only if content is actually unchanged (not just mtime)
                    current_hash = _hash_file(str(fp))
                    if current_hash == entry.content_hash:
                        return f"[File unchanged since last read: {path}]"
                    else:
                        # Content changed despite same mtime - force full read
                        entry.can_dedup = False
                        self._file_states.record_read(fp, offset=offset, limit=limit)
            else:
                # No previous state or marked as not dedupable - read full content
                self._file_states.record_read(fp, offset=offset, limit=limit)
                # Force full read by setting can_dedup to False for this read
                if entry:
                    entry.can_dedup = False

            # Attestation observes the actual descriptor used for this read.
            if _attest:
                from kohaku.agent.tools.read_provenance import locate_read, qualified_text_bytes

                access = current_tool_workspace(self._workspace,
                    restrict_to_workspace=self._restrict_to_workspace,
                    sandbox_restricts_workspace=self._sandbox_restricts_workspace)
                locator = locate_read(fp, access.project_path, self._resource_policy)
                if locator is not None:
                    qualified = stack.enter_context(qualified_text_bytes(
                        fp, max_bytes=self._MAX_FILE_SIZE_BYTES))
            raw = qualified[0] if qualified is not None else fp.read_bytes()
            try:
                text_content = raw.decode("utf-8")
            except UnicodeDecodeError:
                # Match the former eager extractor for known text formats while
                # keeping arbitrary binary files on the guarded error path.
                from kohaku.utils.document import _is_text_extension

                if _is_text_extension(fp.suffix.lower()):
                    text_content = raw.decode("latin-1")
                else:
                    mime = detect_image_mime(raw) or mimetypes.guess_type(path)[0]
                    if mime and mime.startswith("image/"):
                        return build_image_content_blocks(
                            raw,
                            mime,
                            str(fp),
                            f"(Image file: {path})",
                        )
                    return ToolResult.error(
                        f"Error: Cannot read binary file {path} (MIME: {mime or 'unknown'}). "
                        "Only supported text files and images can be read."
                    )

            # Normalize CRLF -> LF before line-splitting. Primarily a Windows
            # concern (git checkouts with autocrlf, editors saving CRLF) but
            # applied on all platforms so downstream StrReplace/Grep behavior
            # is consistent regardless of where the file was written.
            text_content = text_content.replace("\r\n", "\n")

            all_lines = text_content.splitlines()
            total = len(all_lines)

            if offset < 1:
                offset = 1
            if offset > total:
                return ToolResult.error(f"Error: offset {offset} is beyond end of file ({total} lines)")

            start = offset - 1
            end = min(start + (limit or self._DEFAULT_LIMIT), total)
            numbered = [f"{start + i + 1}| {line}" for i, line in enumerate(all_lines[start:end])]
            result = "\n".join(numbered)

            if len(result) > self._MAX_CHARS:
                trimmed: list[str] = []
                chars = 0
                for line in numbered:
                    chars += len(line) + 1
                    if chars > self._MAX_CHARS:
                        break
                    trimmed.append(line)
                end = start + len(trimmed)
                result = "\n".join(trimmed)

            if end < total:
                result += f"\n\n(Showing lines {offset}-{end} of {total}. Use offset={end + 1} to continue.)"
            else:
                result += f"\n\n(End of file — {total} lines total)"
            self._file_states.record_read(fp, offset=offset, limit=limit)
            if qualified is not None and locator is not None:
                import hashlib

                from kohaku.agent.tools.read_provenance import (
                    FilesystemReadReceipt,
                    parse_read_receipt,
                )
                from kohaku.agent.turn import ToolOutcome

                qualified[1]()
                encoded = result.encode('utf-8')
                receipt = FilesystemReadReceipt(locator[0], locator[1], len(encoded),
                                                 hashlib.sha256(encoded).hexdigest())
                # Unsupported locator spellings retain the original inline text.
                try:
                    receipt = parse_read_receipt(receipt.to_dict())
                except ValueError:
                    return result
                return ToolOutcome(content=result, producer_receipt=receipt)
            return result
        except FolderAccessNeededError as e:
            if self._resource_policy is not None:
                from kohaku.agent.tools.workspace import folder_access_outcome

                return folder_access_outcome(e, self._resource_policy)
            return ToolResult.error("Error: file access is unavailable")
        except PermissionError as e:
            return ToolResult.error(f"Error: {e}")
        except Exception as e:
            return ToolResult.error(f"Error reading file: {e}")
        finally:
            stack.close()

    def _read_pdf(self, fp: Path, pages: str | None) -> str:
        from kohaku.utils.document import PdfPageRangeError, PdfSafetyError, extract_pdf_pages

        try:
            extraction = extract_pdf_pages(
                fp,
                pages=pages,
                max_pages=self._MAX_PDF_PAGES,
                max_chars=self._MAX_CHARS,
            )
        except PdfPageRangeError as e:
            return ToolResult.error(f"Error: Invalid page range '{pages}': {e!s}.")
        except PdfSafetyError as e:
            return ToolResult.error(f"Error reading PDF: {e}")
        except Exception as e:
            return ToolResult.error(f"Error reading PDF: {e}")

        if not extraction.text:
            return f"(PDF has no extractable text: {fp})"

        result = extraction.text
        if extraction.end_page < extraction.total_pages - 1:
            next_start = extraction.end_page + 2
            next_end = min(extraction.end_page + 1 + self._MAX_PDF_PAGES, extraction.total_pages)
            result += (
                f"\n\n(Showing pages {extraction.start_page + 1}-{extraction.end_page + 1} "
                f"of {extraction.total_pages}. Use pages='{next_start}-{next_end}' to continue.)"
            )
        return result

    def _read_office_doc(
        self,
        fp: Path,
        offset: int,
        limit: int | None,
    ) -> str:
        from kohaku.utils.document import open_document_line_source

        offset = max(1, offset)
        requested_limit = limit or self._DEFAULT_LIMIT
        source_iterator = None
        try:
            source = open_document_line_source(fp)
            if source is None:
                return ToolResult.error(f"Error: Unsupported file format: {fp.suffix}")
            source_iterator = source.lines
            numbered: list[str] = []
            output_chars = 0
            total_seen = 0
            end = offset - 1
            has_more = False
            line_was_clipped = False

            for line in source_iterator:
                total_seen = line.extracted_line
                if line.extracted_line < offset:
                    continue
                if len(numbered) >= requested_limit:
                    has_more = True
                    break

                rendered = f"{line.extracted_line}| {line.text}"
                extra = 1 if numbered else 0
                if output_chars + extra + len(rendered) > self._MAX_CHARS:
                    if numbered:
                        has_more = True
                        break
                    prefix = f"{line.extracted_line}| "
                    available = max(0, self._MAX_CHARS - len(prefix) - 3)
                    rendered = f"{prefix}{line.text[:available]}..."
                    line_was_clipped = True
                    has_more = True
                numbered.append(rendered)
                output_chars += extra + len(rendered)
                end = line.extracted_line
                if line_was_clipped:
                    break

            if not numbered:
                if total_seen == 0:
                    return (
                        f"({fp.suffix.upper().lstrip('.')} has no extractable text: {fp})"
                    )
                return ToolResult.error(
                    f"Error: offset {offset} is beyond end of extracted document "
                    f"({total_seen} lines)"
                )

            output = "\n".join(numbered)
            if has_more:
                if line_was_clipped:
                    output += (
                        "\n\n(Document text truncated at ~128K chars; line clipped. "
                        f"Use offset={end + 1} to continue.)"
                    )
                else:
                    output += (
                        f"\n\n(Showing extracted lines {offset}-{end}. "
                        f"Use offset={end + 1} to continue.)"
                    )
            else:
                output += f"\n\n(End of document — {total_seen} extracted lines total)"
            return output
        except Exception as e:
            return ToolResult.error(f"Error reading {fp.suffix.upper()} file: {e!s}")
        finally:
            close = getattr(source_iterator, "close", None)
            if close is not None:
                close()


# ---------------------------------------------------------------------------
# write_file
# ---------------------------------------------------------------------------


@tool_parameters(
    tool_parameters_schema(
        path=StringSchema("The file path to write to"),
        content=StringSchema("The content to write"),
        required=["path", "content"],
    )
)
class WriteFileTool(_FsTool):
    """Write content to a file."""

    if TYPE_CHECKING:
        @property
        def parameters(self) -> dict[str, Any]:
            ...

    _scopes = {"core", "subagent", "memory"}

    @property
    def name(self) -> str:
        return "write_file"

    @property
    def description(self) -> str:
        return (
            "Create a new file or intentionally replace an entire file with "
            "the provided content. Overwrites existing files and creates parent "
            "directories as needed. For code changes or partial edits, prefer "
            "apply_patch; use edit_file only for small exact replacements."
        )

    async def publish_binary_output(
        self,
        destination: Path,
        *,
        destination_request: Callable[[], str],
        read_bytes: Callable[[], bytes],
        destination_changed_error: Callable[[], Exception],
    ) -> None:
        """Publish generated bytes atomically after rechecking the locked destination."""
        async with self._mutation_guard(destination):
            if self._resolve_write(destination_request()) != destination:
                raise destination_changed_error()
            intended = read_bytes()
            effect = FilesystemEffectAttempt.enter(self.name, destination, intended)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(intended)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, destination)
                effect.applied = True
                self._record_touch(destination)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

    async def execute(
        self, path: str | None = None, content: str | None = None, **kwargs: Any,
    ) -> "str | ToolOutcome":
        effect: FilesystemEffectAttempt | None = None
        try:
            if not path:
                raise ValueError("Unknown path")
            if content is None:
                raise ValueError("Unknown content")
            fp = self._resolve_write(path)
            async with self._mutation_guard(fp):
                effect = FilesystemEffectAttempt.enter(self.name, fp, content.encode("utf-8"))
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
                effect.applied = True
                self._file_states.record_write(fp)
                self._record_touch(fp)
                return f"Successfully wrote {len(content)} characters to {fp}"
        except asyncio.CancelledError as e:
            if effect is not None:
                raise FilesystemEffectCancelled(str(e), (effect.failed(),)) from e
            raise
        except FolderAccessNeededError as e:
            return self._folder_access_result(e)
        except PermissionError as e:
            return _mutation_error(ToolResult.error(f"Error: {e}"), effect)
        except Exception as e:
            return _mutation_error(ToolResult.error(f"Error writing file: {e}"), effect)


def _mutation_error(result: str, effect: FilesystemEffectAttempt | None) -> "str | ToolOutcome":
    if effect is None:
        return result
    from kohaku.agent.turn import ToolOutcome

    return ToolOutcome(content=result, filesystem_effects=(effect.failed(),))


# ---------------------------------------------------------------------------
# edit_file
# ---------------------------------------------------------------------------

_QUOTE_TABLE = str.maketrans({
    "\u2018": "'", "\u2019": "'",  # curly single → straight
    "\u201c": '"', "\u201d": '"',  # curly double → straight
    "'": "'", '"': '"',            # identity (kept for completeness)
})


def _normalize_quotes(s: str) -> str:
    return s.translate(_QUOTE_TABLE)


def _curly_double_quotes(text: str) -> str:
    parts: list[str] = []
    opening = True
    for ch in text:
        if ch == '"':
            parts.append("\u201c" if opening else "\u201d")
            opening = not opening
        else:
            parts.append(ch)
    return "".join(parts)


def _curly_single_quotes(text: str) -> str:
    parts: list[str] = []
    opening = True
    for i, ch in enumerate(text):
        if ch != "'":
            parts.append(ch)
            continue
        prev_ch = text[i - 1] if i > 0 else ""
        next_ch = text[i + 1] if i + 1 < len(text) else ""
        if prev_ch.isalnum() and next_ch.isalnum():
            parts.append("\u2019")
            continue
        parts.append("\u2018" if opening else "\u2019")
        opening = not opening
    return "".join(parts)


def _preserve_quote_style(old_text: str, actual_text: str, new_text: str) -> str:
    """Preserve curly quote style when a quote-normalized fallback matched."""
    if _normalize_quotes(old_text.strip()) != _normalize_quotes(actual_text.strip()) or old_text == actual_text:
        return new_text

    styled = new_text
    if any(ch in actual_text for ch in ("\u201c", "\u201d")) and '"' in styled:
        styled = _curly_double_quotes(styled)
    if any(ch in actual_text for ch in ("\u2018", "\u2019")) and "'" in styled:
        styled = _curly_single_quotes(styled)
    return styled


def _leading_ws(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _reindent_like_match(old_text: str, actual_text: str, new_text: str) -> str:
    """Preserve the outer indentation from the actual matched block."""
    old_lines = old_text.split("\n")
    actual_lines = actual_text.split("\n")
    if len(old_lines) != len(actual_lines):
        return new_text

    comparable = [
        (old_line, actual_line)
        for old_line, actual_line in zip(old_lines, actual_lines)
        if old_line.strip() and actual_line.strip()
    ]
    if not comparable or any(
        _normalize_quotes(old_line.strip()) != _normalize_quotes(actual_line.strip())
        for old_line, actual_line in comparable
    ):
        return new_text

    old_ws = _leading_ws(comparable[0][0])
    actual_ws = _leading_ws(comparable[0][1])
    if actual_ws == old_ws:
        return new_text

    if old_ws:
        if not actual_ws.startswith(old_ws):
            return new_text
        delta = actual_ws[len(old_ws):]
    else:
        delta = actual_ws

    if not delta:
        return new_text

    return "\n".join((delta + line) if line else line for line in new_text.split("\n"))


@dataclass(slots=True)
class _MatchSpan:
    start: int
    end: int
    text: str
    line: int


def _match_end_line(match: _MatchSpan) -> int:
    comparable = match.text[:-1] if match.text.endswith("\n") else match.text
    return match.line + comparable.count("\n")


def _match_covers_line(match: _MatchSpan, line: int) -> bool:
    return match.line <= line <= _match_end_line(match)


def _find_exact_matches(content: str, old_text: str) -> list[_MatchSpan]:
    matches: list[_MatchSpan] = []
    start = 0
    while True:
        idx = content.find(old_text, start)
        if idx == -1:
            break
        matches.append(
            _MatchSpan(
                start=idx,
                end=idx + len(old_text),
                text=content[idx : idx + len(old_text)],
                line=content.count("\n", 0, idx) + 1,
            )
        )
        start = idx + max(1, len(old_text))
    return matches


def _find_trim_matches(content: str, old_text: str, *, normalize_quotes: bool = False) -> list[_MatchSpan]:
    old_lines = old_text.splitlines()
    if not old_lines:
        return []

    content_lines = content.splitlines()
    content_lines_keepends = content.splitlines(keepends=True)
    if len(content_lines) < len(old_lines):
        return []

    offsets: list[int] = []
    pos = 0
    for line in content_lines_keepends:
        offsets.append(pos)
        pos += len(line)
    offsets.append(pos)

    if normalize_quotes:
        stripped_old = [_normalize_quotes(line.strip()) for line in old_lines]
    else:
        stripped_old = [line.strip() for line in old_lines]

    matches: list[_MatchSpan] = []
    window_size = len(stripped_old)
    for i in range(len(content_lines) - window_size + 1):
        window = content_lines[i : i + window_size]
        if normalize_quotes:
            comparable = [_normalize_quotes(line.strip()) for line in window]
        else:
            comparable = [line.strip() for line in window]
        if comparable != stripped_old:
            continue

        start = offsets[i]
        end = offsets[i + window_size]
        if content_lines_keepends[i + window_size - 1].endswith("\n"):
            end -= 1
        matches.append(
            _MatchSpan(
                start=start,
                end=end,
                text=content[start:end],
                line=i + 1,
            )
        )
    return matches


def _find_quote_matches(content: str, old_text: str) -> list[_MatchSpan]:
    norm_content = _normalize_quotes(content)
    norm_old = _normalize_quotes(old_text)
    matches: list[_MatchSpan] = []
    start = 0
    while True:
        idx = norm_content.find(norm_old, start)
        if idx == -1:
            break
        matches.append(
            _MatchSpan(
                start=idx,
                end=idx + len(old_text),
                text=content[idx : idx + len(old_text)],
                line=content.count("\n", 0, idx) + 1,
            )
        )
        start = idx + max(1, len(norm_old))
    return matches


def _find_matches(content: str, old_text: str) -> list[_MatchSpan]:
    """Locate all matches using progressively looser strategies."""
    for matcher in (
        lambda: _find_exact_matches(content, old_text),
        lambda: _find_trim_matches(content, old_text),
        lambda: _find_trim_matches(content, old_text, normalize_quotes=True),
        lambda: _find_quote_matches(content, old_text),
    ):
        matches = matcher()
        if matches:
            return matches
    return []


def _collapse_internal_whitespace(text: str) -> str:
    return "\n".join(" ".join(line.split()) for line in text.splitlines())


def _diagnose_near_match(old_text: str, actual_text: str) -> list[str]:
    """Return actionable hints describing why text was close but not exact."""
    hints: list[str] = []

    if old_text.lower() == actual_text.lower() and old_text != actual_text:
        hints.append("letter case differs")
    if _collapse_internal_whitespace(old_text) == _collapse_internal_whitespace(actual_text) and old_text != actual_text:
        hints.append("whitespace differs")
    if old_text.rstrip("\n") == actual_text.rstrip("\n") and old_text != actual_text:
        hints.append("trailing newline differs")
    if _normalize_quotes(old_text) == _normalize_quotes(actual_text) and old_text != actual_text:
        hints.append("quote style differs")

    return hints


def _best_window(old_text: str, content: str) -> tuple[float, int, list[str], list[str]]:
    """Find the closest line-window match and return ratio/start/snippet/hints."""
    lines = content.splitlines(keepends=True)
    old_lines = old_text.splitlines(keepends=True)
    window = max(1, len(old_lines))

    best_ratio, best_start = -1.0, 0
    best_window_lines: list[str] = []

    for i in range(max(1, len(lines) - window + 1)):
        current = lines[i : i + window]
        ratio = difflib.SequenceMatcher(None, old_lines, current).ratio()
        if ratio > best_ratio:
            best_ratio, best_start = ratio, i
            best_window_lines = current

    actual_text = "".join(best_window_lines).replace("\r\n", "\n").rstrip("\n")
    hints = _diagnose_near_match(old_text.replace("\r\n", "\n").rstrip("\n"), actual_text)
    return best_ratio, best_start, best_window_lines, hints


@dataclass(frozen=True, slots=True)
class EditCandidate:
    """The file bytes a validated edit would replace, and the bytes it would write."""

    before: bytes | None
    after: bytes

    def content_binding(self) -> EditContentBinding:
        return (
            hashlib.sha256(self.before).hexdigest() if self.before is not None else None,
            hashlib.sha256(self.after).hexdigest(),
        )


@tool_parameters(
    tool_parameters_schema(
        path=StringSchema("The file path to edit"),
        old_text=StringSchema("The text to find and replace; copy it from read_file."),
        new_text=StringSchema(
            "The replacement text; must differ from old_text for an existing file."
        ),
        replace_all=BooleanSchema(description="Replace all occurrences (default false)"),
        occurrence=IntegerSchema(
            description="Optional 1-based occurrence to replace when old_text appears multiple times.",
            minimum=1,
            nullable=True,
        ),
        line_hint=IntegerSchema(
            description=(
                "Optional exact 1-based target line copied from read_file. "
                "The selected old_text match must cover this line."
            ),
            minimum=1,
            nullable=True,
        ),
        expected_replacements=IntegerSchema(
            description="Optional guard for the number of replacements that must be made.",
            minimum=1,
            nullable=True,
        ),
        required=["path", "old_text", "new_text"],
    )
)
class EditFileTool(_FsTool):
    """Edit a file by replacing text with fallback matching."""

    if TYPE_CHECKING:
        @property
        def parameters(self) -> dict[str, Any]:
            ...

    _scopes = {"core", "subagent", "memory"}

    _MAX_EDIT_FILE_SIZE = 1024 * 1024 * 1024  # 1 GiB
    _MARKDOWN_EXTS = frozenset({".md", ".mdx", ".markdown"})

    @property
    def name(self) -> str:
        return "edit_file"

    @property
    def description(self) -> str:
        return (
            "Perform a small, exact replacement in one file. "
            "Use write_file for new files or intentional full-file rewrites. "
            "occurrence, line_hint, and replace_all=true are mutually exclusive."
        )

    @staticmethod
    def _strip_trailing_ws(text: str) -> str:
        """Strip trailing whitespace from each line."""
        return "\n".join(line.rstrip() for line in text.split("\n"))

    @classmethod
    def prepare_edit(
        cls, fp: Path, /, path: str | None = None, old_text: str | None = None,
        new_text: str | None = None, replace_all: bool = False, occurrence: int | None = None,
        line_hint: int | None = None, expected_replacements: int | None = None, **kwargs: object,
    ) -> EditCandidate | str:
        """Prepare against a resolved write target, without writing or tracking an effect."""
        try:
            return cls._prepare_edit(
                fp, path, old_text, new_text, replace_all, occurrence, line_hint,
                expected_replacements,
            )
        except (OSError, ValueError) as exc:
            return ToolResult.error(f"Error editing file: {exc}")

    @classmethod
    def _prepare_edit(
        cls, fp: Path, path: str | None, old_text: str | None, new_text: str | None,
        replace_all: bool, occurrence: int | None, line_hint: int | None,
        expected_replacements: int | None,
    ) -> EditCandidate | str:
        if not path:
            raise ValueError("Unknown path")
        if old_text is None:
            raise ValueError("Unknown old_text")
        if new_text is None:
            raise ValueError("Unknown new_text")
        if occurrence is not None and occurrence < 1:
            return ToolResult.error("Error: occurrence must be >= 1.")
        if line_hint is not None and line_hint < 1:
            return ToolResult.error("Error: line_hint must be >= 1.")
        if expected_replacements is not None and expected_replacements < 1:
            return ToolResult.error("Error: expected_replacements must be >= 1.")

        try:
            file_info = fp.stat()
        except FileNotFoundError:
            if old_text == "":
                return EditCandidate(before=None, after=new_text.encode("utf-8"))
            return cls._file_not_found_msg(path, fp)
        if old_text == new_text:
            return ToolResult.error("Error: new_text must be different from old_text.")
        if not stat.S_ISREG(file_info.st_mode):
            return ToolResult.error(f"Error: Cannot edit a non-regular file: {path}.")
        if (size := file_info.st_size) > cls._MAX_EDIT_FILE_SIZE:
            return ToolResult.error(f"Error: File too large to edit ({size / (1024**3):.1f} GiB). Maximum is 1 GiB.")

        raw = fp.read_bytes()
        if old_text == "":
            if raw.decode("utf-8").strip():
                return ToolResult.error(f"Error: Cannot create file — {path} already exists and is not empty.")
            return EditCandidate(before=raw, after=new_text.encode("utf-8"))

        uses_crlf = b"\r\n" in raw
        content = raw.decode("utf-8").replace("\r\n", "\n")
        norm_old = old_text.replace("\r\n", "\n")
        matches = _find_matches(content, norm_old)

        if not matches:
            return cls._not_found_msg(old_text, content, path)
        count = len(matches)
        if replace_all and occurrence is not None:
            return ToolResult.error("Error: occurrence cannot be used with replace_all=true.")
        if replace_all and line_hint is not None:
            return ToolResult.error("Error: line_hint cannot be used with replace_all=true.")
        if occurrence is not None and line_hint is not None:
            return ToolResult.error("Error: line_hint cannot be used with occurrence.")
        if occurrence is not None and occurrence > count:
            return ToolResult.error(
                f"Error: occurrence {occurrence} is out of range; "
                f"old_text appears {count} time(s)."
            )
        if count > 1 and not replace_all and occurrence is None and line_hint is None:
            line_numbers = [match.line for match in matches]
            preview = ", ".join(f"line {n}" for n in line_numbers[:3])
            if len(line_numbers) > 3:
                preview += ", ..."
            location_hint = f" at {preview}" if preview else ""
            return (
                f"Warning: old_text appears {count} times{location_hint}. "
                "Provide more context, set occurrence to choose one match, "
                "or set replace_all=true."
            )

        norm_new = new_text.replace("\r\n", "\n")

        # Trailing whitespace stripping (skip markdown to preserve double-space line breaks)
        if fp.suffix.lower() not in cls._MARKDOWN_EXTS:
            norm_new = cls._strip_trailing_ws(norm_new)

        if replace_all:
            selected = matches
        elif occurrence is not None:
            selected = [matches[occurrence - 1]]
        elif line_hint is not None:
            candidates = [match for match in matches if _match_covers_line(match, line_hint)]
            if not candidates:
                locations = ", ".join(f"line {match.line}" for match in matches[:3])
                if len(matches) > 3:
                    locations += ", ..."
                return ToolResult.error(
                    f"Error: line_hint {line_hint} does not match the old_text location. "
                    f"old_text appears at {locations}. Re-read the intended region and "
                    "copy old_text that covers the target line."
                )
            if len(candidates) > 1:
                return ToolResult.error(
                    f"Error: line_hint {line_hint} is ambiguous; "
                    f"old_text appears {len(candidates)} times on that line."
                )
            selected = candidates
        else:
            selected = [matches[0]]
        if expected_replacements is not None and len(selected) != expected_replacements:
            return ToolResult.error(
                f"Error: expected {expected_replacements} replacements but "
                f"would make {len(selected)}."
            )
        new_content = content
        for match in reversed(selected):
            replacement = _preserve_quote_style(norm_old, match.text, norm_new)
            replacement = _reindent_like_match(norm_old, match.text, replacement)

            # Delete-line cleanup: when deleting text (new_text=''), consume trailing
            # newline to avoid leaving a blank line
            end = match.end
            if replacement == "" and not match.text.endswith("\n") and content[end:end + 1] == "\n":
                end += 1

            new_content = new_content[: match.start] + replacement + new_content[end:]
        if uses_crlf:
            new_content = new_content.replace("\n", "\r\n")

        return EditCandidate(before=raw, after=new_content.encode("utf-8"))

    async def execute(
        self, path: str | None = None, old_text: str | None = None,
        new_text: str | None = None,
        replace_all: bool = False, occurrence: int | None = None,
        line_hint: int | None = None, expected_replacements: int | None = None, **kwargs: Any,
    ) -> "str | ToolOutcome":
        effect: FilesystemEffectAttempt | None = None
        try:
            if not path:
                raise ValueError("Unknown path")
            fp = self._resolve_write(path)
            async with self._mutation_guard(fp):
                # Lock acquisition is an await boundary. Neither the target
                # nor the assessed candidate can change across it.
                if self._resolve_write(path) != fp:
                    return ToolResult.error("Error: Edit target changed while acquiring its lock.")
                candidate = self.prepare_edit(
                    fp, path, old_text, new_text, replace_all, occurrence, line_hint,
                    expected_replacements,
                )
                if isinstance(candidate, str):
                    return candidate
                assessed_edit = _assessed_write_var.get()[1]
                if assessed_edit is not None and candidate.content_binding() != assessed_edit:
                    return ToolResult.error(
                        "Error: File or edit changed after risk assessment. Re-read and retry the edit."
                    )
                creating = candidate.before is None
                warning = self._file_states.check_read(fp) if old_text else None
                effect = FilesystemEffectAttempt.enter(self.name, fp, candidate.after)
                if creating:
                    fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(candidate.after)
                effect.applied = True
                self._file_states.record_write(fp)
                self._record_touch(fp)
                message = f"Successfully {'created' if creating else 'edited'} {fp}"
                return f"{warning}\n{message}" if warning else message
        except asyncio.CancelledError as e:
            if effect is not None:
                raise FilesystemEffectCancelled(str(e), (effect.failed(),)) from e
            raise
        except FolderAccessNeededError as e:
            return self._folder_access_result(e)
        except PermissionError as e:
            return _mutation_error(ToolResult.error(f"Error: {e}"), effect)
        except Exception as e:
            return _mutation_error(ToolResult.error(f"Error editing file: {e}"), effect)

    @staticmethod
    def _file_not_found_msg(path: str, fp: Path) -> str:
        """Build an error message with 'Did you mean ...?' suggestions."""
        parent = fp.parent
        suggestions: list[str] = []
        if parent.is_dir():
            siblings = [f.name for f in parent.iterdir() if f.is_file()]
            close = difflib.get_close_matches(fp.name, siblings, n=3, cutoff=0.6)
            suggestions = [str(parent / c) for c in close]
        parts = [f"Error: File not found: {path}"]
        if suggestions:
            parts.append("Did you mean: " + ", ".join(suggestions) + "?")
        return ToolResult.error("\n".join(parts))

    @staticmethod
    def _not_found_msg(old_text: str, content: str, path: str) -> str:
        best_ratio, best_start, best_window_lines, hints = _best_window(old_text, content)
        if best_ratio > 0.5:
            diff = "\n".join(difflib.unified_diff(
                old_text.splitlines(keepends=True),
                best_window_lines,
                fromfile="old_text (provided)",
                tofile=f"{path} (actual, line {best_start + 1})",
                lineterm="",
            ))
            hint_text = ""
            if hints:
                hint_text = "\nPossible cause: " + ", ".join(hints) + "."
            return ToolResult.error(
                f"Error: old_text not found in {path}."
                f"{hint_text}\nBest match ({best_ratio:.0%} similar) at line {best_start + 1}:\n{diff}"
            )

        if hints:
            return ToolResult.error(
                f"Error: old_text not found in {path}. "
                f"Possible cause: {', '.join(hints)}. "
                "Copy the exact text from read_file and try again."
            )
        return ToolResult.error(f"Error: old_text not found in {path}. No similar text found. Verify the file content.")


# ---------------------------------------------------------------------------
# list_dir
# ---------------------------------------------------------------------------

@tool_parameters(
    tool_parameters_schema(
        path=StringSchema("The directory path to list"),
        recursive=BooleanSchema(description="Recursively list all files (default false)"),
        max_entries=IntegerSchema(
            description="Maximum entries to return (default 200)",
            minimum=1,
        ),
        required=["path"],
    )
)
class ListDirTool(_FsTool):
    """List directory contents with optional recursion."""

    if TYPE_CHECKING:
        @property
        def parameters(self) -> dict[str, Any]:
            ...

    _scopes = {"core", "subagent"}

    _DEFAULT_MAX = 200
    _IGNORE_DIRS = {
        ".git", "node_modules", "__pycache__", ".venv", "venv",
        "dist", "build", ".tox", ".mypy_cache", ".pytest_cache",
        ".ruff_cache", ".coverage", "htmlcov",
    }

    @property
    def name(self) -> str:
        return "list_dir"

    @property
    def description(self) -> str:
        return (
            "List the contents of a directory. "
            "Set recursive=true to explore nested structure. "
            "Common noise directories (.git, node_modules, __pycache__, etc.) are auto-ignored."
        )

    @property
    def read_only(self) -> bool:
        return True

    async def execute(
        self, path: str | None = None, recursive: bool = False,
        max_entries: int | None = None, **kwargs: Any,
    ) -> "str | ToolOutcome":
        try:
            if path is None:
                raise ValueError("Unknown path")
            dp = self._resolve(path)
            if not dp.exists():
                return ToolResult.error(f"Error: Directory not found: {path}")
            if not dp.is_dir():
                return ToolResult.error(f"Error: Not a directory: {path}")

            cap = max_entries or self._DEFAULT_MAX
            items: list[str] = []
            total = 0

            if recursive:
                for item in sorted(dp.rglob("*")):
                    if any(p in self._IGNORE_DIRS for p in item.parts):
                        continue
                    if _is_blocked(item) or self._is_hidden(item):
                        continue
                    try:
                        if self._resource_policy:
                            self._resource_policy.validate_path(item.resolve(), "read")
                    except PermissionError:
                        continue
                    total += 1
                    if len(items) < cap:
                        rel = item.relative_to(dp)
                        items.append(f"{rel}/" if item.is_dir() else str(rel))
            else:
                for item in sorted(dp.iterdir()):
                    if item.name in self._IGNORE_DIRS:
                        continue
                    if _is_blocked(item) or self._is_hidden(item):
                        continue
                    try:
                        if self._resource_policy:
                            self._resource_policy.validate_path(item.resolve(), "read")
                    except PermissionError:
                        continue
                    total += 1
                    if len(items) < cap:
                        pfx = "📁 " if item.is_dir() else "📄 "
                        items.append(f"{pfx}{item.name}")

            if not items and total == 0:
                return f"Directory {path} is empty"

            result = "\n".join(items)
            if total > cap:
                result += f"\n\n(truncated, showing first {cap} of {total} entries)"
            return result
        except FolderAccessNeededError as e:
            if self._resource_policy is not None:
                from kohaku.agent.tools.workspace import folder_access_outcome

                return folder_access_outcome(e, self._resource_policy)
            return ToolResult.error("Error: file access is unavailable")
        except PermissionError as e:
            return ToolResult.error(f"Error: {e}")
        except Exception as e:
            return ToolResult.error(f"Error listing directory: {e}")


_BLOCKED_FILENAMES: frozenset[str] = frozenset({
    ".env",
    ".env.local",
    ".env.development",
    ".env.production",
    ".env.staging",
    ".env.test",
})


def _is_blocked(path: Path) -> bool:
    """Return True if *path* matches a blocked filename."""
    return path.name in _BLOCKED_FILENAMES


class SearchFilesTool(_FsTool):
    """Search bounded UTF-8 repository text without invoking a shell."""

    _plugin_discoverable = False

    @property
    def read_only(self) -> bool:
        return True

    _DEFAULT_MAX_RESULTS = 100
    _MAX_RESULTS = 500
    _DEFAULT_MAX_OUTPUT_CHARS = 20_000
    _MAX_OUTPUT_CHARS = 50_000
    _MAX_QUERY_CHARS = 500
    _MAX_FILE_BYTES = 2_000_000
    _MAX_LINE_CHARS = 2_000

    @property
    def name(self) -> str:
        return "search_files"

    @property
    def description(self) -> str:
        return (
            "Search UTF-8 text files under a workspace or permitted context-repository path. "
            "Search is literal, bounded, read-only, and skips protected, binary, and common "
            "dependency/cache directories."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Literal text to find (not a shell or regular expression).",
                    "minLength": 1,
                    "maxLength": self._MAX_QUERY_CHARS,
                },
                "path": {
                    "type": "string",
                    "description": "Directory below the workspace or permitted context root.",
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": "Whether matching respects letter case (default false).",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum matching lines to return (default 100, max 500).",
                    "minimum": 1,
                    "maximum": self._MAX_RESULTS,
                },
                "max_output_chars": {
                    "type": "integer",
                    "description": "Maximum response size (default 20,000, max 50,000).",
                    "minimum": 1_000,
                    "maximum": self._MAX_OUTPUT_CHARS,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        }

    async def execute(
        self,
        query: str | None = None,
        path: str = ".",
        case_sensitive: bool = False,
        max_results: int | None = None,
        max_output_chars: int | None = None,
        **kwargs: Any,
    ) -> "str | ToolOutcome":
        """Return bounded ``path:line: text`` matches, never modifying files."""
        try:
            if not isinstance(query, str) or not query:
                return "Error: search query must be a non-empty string"
            if len(query) > self._MAX_QUERY_CHARS:
                return f"Error: search query exceeds {self._MAX_QUERY_CHARS} characters"
            if not isinstance(cast(object, path), str) or not path:
                return "Error: search path must be a non-empty directory path"

            root = self._resolve(path, "list")
            if not root.exists():
                return f"Error: Directory not found: {path}"
            if not root.is_dir():
                return f"Error: Not a directory: {path}"

            result_limit = max_results or self._DEFAULT_MAX_RESULTS
            if isinstance(result_limit, bool) or not isinstance(cast(object, result_limit), int):
                return "Error: max_results must be an integer"
            result_limit = max(1, min(result_limit, self._MAX_RESULTS))
            output_limit = max_output_chars or self._DEFAULT_MAX_OUTPUT_CHARS
            if isinstance(output_limit, bool) or not isinstance(cast(object, output_limit), int):
                return "Error: max_output_chars must be an integer"
            output_limit = max(1_000, min(output_limit, self._MAX_OUTPUT_CHARS))
            needle = query if case_sensitive else query.casefold()
            matches: list[str] = []
            total_matches = 0

            for candidate in self._iter_files(root):
                if total_matches > result_limit:
                    break
                try:
                    # Resolve and validate every candidate rather than relying
                    # solely on the root check. This enforces context-repo
                    # readable/protected patterns during traversal as well.
                    readable = self._resolve(str(candidate), "read")
                    if readable != candidate:
                        candidate = readable
                    raw = candidate.read_bytes()
                    if len(raw) > self._MAX_FILE_BYTES or b"\x00" in raw[:8192]:
                        continue
                    text = raw.decode("utf-8")
                except (OSError, UnicodeDecodeError, PermissionError):
                    continue

                for line_number, line in enumerate(text.splitlines(), start=1):
                    haystack = line if case_sensitive else line.casefold()
                    if needle not in haystack:
                        continue
                    total_matches += 1
                    if len(matches) < result_limit:
                        try:
                            relative = candidate.relative_to(root)
                        except ValueError:
                            relative = candidate.name
                        display = line[: self._MAX_LINE_CHARS]
                        if len(line) > self._MAX_LINE_CHARS:
                            display += "..."
                        matches.append(f"{relative}:{line_number}: {display}")
                    if total_matches > result_limit:
                        break

            if not matches:
                return f"No matches for {query!r} under {path}"

            result = "\n".join(matches)
            if total_matches > result_limit:
                result += (
                    f"\n\n(truncated, showing first {result_limit} matches; "
                    "increase max_results to inspect more)"
                )
            if len(result) > output_limit:
                result = result[:output_limit].rstrip()
                result += f"\n\n(output truncated at {output_limit} characters)"
            return result
        except FolderAccessNeededError as exc:
            if self._resource_policy is not None:
                from kohaku.agent.tools.workspace import folder_access_outcome

                return folder_access_outcome(exc, self._resource_policy)
            return ToolResult.error("Error: file access is unavailable")
        except PermissionError as exc:
            return f"Error: {exc}"
        except Exception as exc:
            return f"Error searching files: {exc}"

    def _iter_files(self, root: Path):
        """Yield regular files while refusing symlinks and ignored directories."""
        pending = [root]
        ignored = ListDirTool._IGNORE_DIRS
        while pending:
            directory = pending.pop()
            try:
                entries = sorted(directory.iterdir(), key=lambda item: item.name)
            except OSError:
                continue
            for entry in entries:
                if entry.is_symlink() or entry.name in ignored or _is_blocked(entry):
                    continue
                if self._is_hidden(entry):
                    continue
                try:
                    if entry.is_dir():
                        pending.append(entry)
                    elif entry.is_file():
                        yield entry
                except OSError:
                    continue
