"""Shared path, scope, and capability policy for external harnesses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from kohaku.agent.permission_rules import (
    matches_sandbox_excluded_command,
    sandbox_exec_risk_reason,
)
from kohaku.harness.registry import KOHAKU_MCP_TOOL_PREFIX, HarnessSpec


def build_private_roots(
    state_dir: Path | None,
    extra_private_roots: tuple[Path, ...],
) -> tuple[Path, ...]:
    """Return deduplicated raw and resolved private roots denied to external harnesses."""
    candidates: list[Path] = [*(Path.home() / name for name in (".kohaku", ".ssh", ".aws"))]
    if state_dir is not None:
        candidates.append(state_dir)
    candidates.extend(extra_private_roots)
    return tuple(dict.fromkeys((*candidates, *(root.resolve() for root in candidates))))


@dataclass(slots=True)
class ExternalPathPolicy:
    """Shared path/write-scope/command guard enforced across all external harnesses."""

    spec: HarnessSpec
    workspace: Path
    private_roots: tuple[Path, ...]
    write_scope: tuple[Path, ...] | None
    sandboxed: bool
    sandbox_excluded_commands: tuple[str, ...]
    exact_write_paths: frozenset[Path]
    allowed_tools: frozenset[str] | None
    bridged_tools: frozenset[str] = frozenset()
    allow_bridged_tools: bool = True
    extra_read_dirs: tuple[Path, ...] = ()

    def resolve_path(
        self,
        value: object,
        *,
        allow_extra_dirs: bool = False,
    ) -> Path | None:
        if not isinstance(value, str) or not value or "\0" in value:
            return None
        try:
            lexical = self.workspace / Path(value).expanduser()
            target = lexical.resolve()
        except (OSError, ValueError, RuntimeError):
            return None
        if any(
            lexical.is_relative_to(root) or target.is_relative_to(root)
            for root in self.private_roots
        ):
            return None
        if self.sandboxed:
            allowed_roots: tuple[Path, ...] = (self.workspace,)
            if allow_extra_dirs:
                extra: list[Path] = [*self.extra_read_dirs]
                if self.write_scope:
                    extra.extend(self.write_scope)
                allowed_roots = (self.workspace, *(root.resolve() for root in extra))
            if not any(target.is_relative_to(root) for root in allowed_roots):
                return None
        return target

    def is_within_write_scope(self, target: Path) -> bool:
        if self.write_scope is None:
            return True
        if self.write_scope == ():
            return False
        return any(
            target == root
            or (root not in self.exact_write_paths and target.is_relative_to(root))
            for root in self.write_scope
        )

    def _bridged_tool_allowed(self, name: str) -> bool:
        if not self.allow_bridged_tools or name not in self.bridged_tools:
            return False
        if self.allowed_tools is None:
            return True
        unwrapped = (
            name.removeprefix(KOHAKU_MCP_TOOL_PREFIX)
            if name.startswith(KOHAKU_MCP_TOOL_PREFIX)
            else name
        )
        return name in self.allowed_tools or unwrapped in self.allowed_tools

    def check_tool(
        self,
        name: str,
        arguments: dict[str, object],
    ) -> tuple[Literal["allow", "deny", "ask"], str, dict[str, object]]:
        if name in self.bridged_tools:
            if self._bridged_tool_allowed(name):
                return "allow", "", arguments
            return "deny", "This tool is outside the admitted scope.", arguments
        if self.allowed_tools is not None and name not in self.allowed_tools:
            return "deny", "This tool is outside the admitted scope.", arguments
        if name in self.spec.non_path_read_tools:
            return "allow", "", arguments
        if name in self.spec.path_read_tools or name in self.spec.edit_tools:
            search = name in self.spec.search_tools
            is_edit = name in self.spec.edit_tools
            path_key, raw_path = self.spec.extract_path_arg(
                name, arguments, default_workspace=self.workspace,
            )
            allow_extra = (not is_edit and bool(self.extra_read_dirs)) or (
                is_edit and bool(self.write_scope)
            )
            target = self.resolve_path(raw_path, allow_extra_dirs=allow_extra)
            if target is None or (
                search and any(root.is_relative_to(target) for root in self.private_roots)
            ):
                return "deny", "The tool path is outside the admitted read scope.", arguments
            if is_edit and not self.is_within_write_scope(target):
                return "deny", "The file is outside the admitted write scope.", arguments
            if name in {"Glob", "find_by_name"}:
                raw_pattern = arguments.get("pattern")
                if not isinstance(raw_pattern, str):
                    raw_pattern = arguments.get("Pattern")
                if isinstance(raw_pattern, str):
                    pattern = Path(raw_pattern)
                    if pattern.is_absolute() or ".." in pattern.parts:
                        return "deny", "The search pattern is outside the admitted read scope.", arguments
            if path_key is not None:
                return "allow", "", {**arguments, path_key: str(target)}
            return "allow", "", arguments
        if name in self.spec.exec_tools:
            if self.write_scope == ():
                return "deny", "This tool is outside the admitted scope.", arguments
            command = self.spec.extract_command_arg(arguments)
            if not command:
                return "deny", "The shell command is missing.", arguments
            unsandboxed = arguments.get("dangerouslyDisableSandbox", False)
            if not isinstance(unsandboxed, bool):
                return "deny", "The sandbox override must be a boolean.", arguments
            if self.sandboxed and unsandboxed and self.write_scope is not None:
                return "deny", "This assignment requires sandboxed shell commands.", arguments
            if risk := sandbox_exec_risk_reason(command):
                return "ask", f"Allow the command to {risk}?", arguments
            if self.sandboxed and matches_sandbox_excluded_command(
                command, self.sandbox_excluded_commands,
            ):
                return "allow", "", {**arguments, "dangerouslyDisableSandbox": True}
            if self.sandboxed and unsandboxed:
                return "ask", "Allow this command to run outside the sandbox?", arguments
            return "allow", "", arguments
        return "deny", "This tool is outside the admitted scope.", arguments
