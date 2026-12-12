"""Publish a plan, document, or media file to the current chat."""

from __future__ import annotations

import asyncio
import json
import mimetypes
from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any

from kohaku.agent.tools.base import Tool, ToolResult, tool_parameters
from kohaku.agent.tools.context import ToolContext, current_request_context
from kohaku.agent.tools.filesystem import ReadFileTool
from kohaku.agent.tools.path_utils import current_media_read_root
from kohaku.utils.artifacts import (
    ArtifactError,
    session_artifact_id,
    session_artifact_path_allowed,
    store_session_artifact,
)


@tool_parameters({
    "type": "object",
    "additionalProperties": False,
    "required": ["kind", "title"],
    "properties": {
        "kind": {"type": "string", "enum": ["plan", "document", "media"]},
        "title": {"type": "string"},
        "content": {"type": "string", "description": "Text to save as a plan or document."},
        "path": {"type": "string", "description": "Path to an existing readable file."},
        "filename": {"type": "string", "description": "Optional file name, such as plan.md."},
        "slug": {"type": "string", "description": "Optional base name to reuse for updates."},
        "artifact_id": {"type": "string", "description": "ID of a saved artifact to update."},
        "mime": {"type": "string", "description": "Content type. Defaults to text/markdown for text."},
    },
})
class PublishArtifactTool(Tool):
    """Publish files through the session artifact and workspace read policies."""

    if TYPE_CHECKING:
        @property
        def parameters(self) -> dict[str, Any]:
            ...

    def __init__(self, reader: ReadFileTool, *, live_plan_hint: bool = False):
        self._reader = reader
        self._live_plan_hint = live_plan_hint

    @classmethod
    def enabled(cls, ctx: ToolContext) -> bool:
        return ctx.config.file.enable

    @classmethod
    def create(cls, ctx: ToolContext) -> PublishArtifactTool:
        return cls(ReadFileTool.create(ctx), live_plan_hint=ctx.config.plan.mode == "on")

    @property
    def name(self) -> str:
        return "publish_artifact"

    @property
    def description(self) -> str:
        text = (
            "Make a plan, document, or media file available in this chat. "
            "Use content to save a plan or document outside the workspace. "
            "Use path to share an existing file. Reuse its artifact ID to update saved text."
        )
        if self._live_plan_hint:
            # Names update_plan, so only when it is exposed on every turn (mode=on).
            text += (
                " For a live progress checklist during execution, "
                "use update_plan when available."
            )
        return text

    async def execute(
        self,
        kind: str,
        title: str,
        content: str | None = None,
        path: str | None = None,
        filename: str | None = None,
        slug: str | None = None,
        artifact_id: str | None = None,
        mime: str | None = None,
        **kwargs: object,
    ) -> ToolResult:
        request = current_request_context()
        if request is None or not request.session_key or not request.persistent_session:
            return ToolResult.error("Error: Open a saved chat to publish an artifact.")
        session_key = request.session_key
        if kind not in {"plan", "document", "media"} or not title.strip():
            return ToolResult.error("Error: Specify an artifact kind and title.")
        if (content is None) == (path is None):
            return ToolResult.error("Error: Specify either content or a file path.")

        media_root = current_media_read_root()
        artifact: Mapping[str, object]
        try:
            if content is not None:
                if kind != "plan" and kind != "document":
                    raise ArtifactError("Only plans and documents can contain text.")
                artifact = await asyncio.to_thread(
                    store_session_artifact,
                    session_key=session_key,
                    kind=kind,
                    title=title.strip(),
                    content=content,
                    filename=filename,
                    slug=slug,
                    artifact_id=artifact_id,
                    mime=mime or "text/markdown",
                    media_root=media_root,
                )
            else:
                if not path or any(value is not None for value in (filename, slug, artifact_id)):
                    raise ArtifactError("Specify an existing file path.")
                target = self._reader.resolve_read_path(path)
                if not target.is_file() or not session_artifact_path_allowed(
                    target, media_root=media_root, session_key=session_key
                ):
                    raise ArtifactError("The file is not available in this chat.")
                artifact = {
                    "id": session_artifact_id(str(target)),
                    "kind": kind,
                    "title": title.strip(),
                    "path": str(target),
                    "mime": mime or mimetypes.guess_type(target.name)[0] or "application/octet-stream",
                    "created_at": datetime.now().astimezone().isoformat(),
                }
        except (OSError, ValueError, RuntimeError) as exc:
            return ToolResult.error(f"Error: {exc}")

        summary = {key: artifact[key] for key in ("id", "kind", "title", "path")}
        return ToolResult(json.dumps(summary, ensure_ascii=False), session_artifacts=(artifact,))
