"""Shared workspace continuity guidance for native and external harnesses."""

from __future__ import annotations

from pathlib import Path

from kohaku.runtime_context import (
    RuntimeContextBlock,
    runtime_metadata_value,
    wrap_runtime_context_lines,
)

WORKSPACE_CONTINUITY_SOURCE = "workspace_continuity"

SHARED_WORKSPACE_FILE_GUIDANCE = (
    "Inspect the active folder and its instructions before creating project files. "
    "Follow existing names and subfolders. Locate the current requirements and the files for "
    "this task. Check the latest user corrections against the approved source. Treat prior "
    "outputs and agent summaries as history.\n"
    "Reuse an existing file when the task calls for an update. Preserve unrelated changes and "
    "approved versions. If the expected source is missing, check authorized project references "
    "before creating another copy. If sources conflict, identify the disputed decision before "
    "proceeding.\n"
    "Keep temporary files separate from deliverables. Verify the saved result at its intended "
    "path. Report the project-relative path and any unresolved conflict. Never move or delete "
    "unrelated files during routine work."
)


def build_workspace_continuity_block(
    active_folder: Path,
    *,
    project_root: Path | None = None,
    parent_instructions: str = "",
    include_file_guidance: bool = True,
) -> RuntimeContextBlock:
    """Build one turn-only workspace continuity block shared across all execution backends."""
    resolved_active = active_folder.expanduser().resolve(strict=False)
    lines: list[str] = [
        f"Active_Workspace: {runtime_metadata_value(str(resolved_active))}",
    ]
    if project_root is not None:
        resolved_root = project_root.expanduser().resolve(strict=False)
        if resolved_root != resolved_active and resolved_active.is_relative_to(resolved_root):
            lines.append(f"Project_Root: {runtime_metadata_value(str(resolved_root))}")
    if include_file_guidance:
        lines.append("Workspace_File_Guidance:")
        for paragraph in SHARED_WORKSPACE_FILE_GUIDANCE.splitlines():
            lines.append(f"  {paragraph}")
    content = wrap_runtime_context_lines(lines)
    if parent_instructions.strip():
        content = (
            f"{content}\n\n"
            f"# Parent Project Instructions\n\n{parent_instructions.strip()}"
        )
    return RuntimeContextBlock(
        source=WORKSPACE_CONTINUITY_SOURCE,
        content=content,
        retention="turn_only",
    )


__all__ = [
    "SHARED_WORKSPACE_FILE_GUIDANCE",
    "WORKSPACE_CONTINUITY_SOURCE",
    "build_workspace_continuity_block",
]
