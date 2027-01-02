"""Kohaku Home tool that creates Projects when the owner asks."""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from kohaku.agent.tools.base import Tool, ToolResult
from kohaku.agent.tools.context import current_request_context
from kohaku.projects.assistant_tools import MANAGE_PROJECTS_TOOL_NAME
from kohaku.projects.context_provider import is_home_assistant_context
from kohaku.projects.projection import MAX_OVERVIEW_LIMIT
from kohaku.projects.store import WorkStoreError

if TYPE_CHECKING:
    from kohaku.projects.mutations import ProjectsMutationService
    from kohaku.projects.projection import ProjectsReadProjection

_MAX_NAME_CHARS = 120
_MAX_TEXT_CHARS = 2_000
_MAX_WORKSPACES = 8


def _home_key(provider: str | Callable[[], str | None]) -> str | None:
    if not callable(provider):
        return provider
    try:
        return provider()
    except Exception:
        return None


def _text(value: object, *, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()[:limit]


def _single_workspace(raw: object, *, field_name: str) -> str | None:
    """Return one canonical existing directory path, or ``None`` when omitted."""
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{field_name} must be a non-empty absolute folder path")
    path = Path(raw.strip()).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{field_name} must be an absolute path: {raw!r}")
    resolved = path.resolve()
    if not resolved.is_dir():
        raise ValueError(f"{field_name} does not exist: {raw!r}")
    return str(resolved)


def _workspace_refs(raw: object) -> list[str]:
    """Return canonical existing directories, or raise ``ValueError``."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("workspace_refs must be a list of absolute folder paths")
    refs: list[str] = []
    for item in cast(list[object], raw)[: _MAX_WORKSPACES + 1]:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("workspace_refs entries must be non-empty strings")
        path = Path(item.strip()).expanduser()
        if not path.is_absolute():
            raise ValueError(f"workspace folder must be an absolute path: {item!r}")
        resolved = path.resolve()
        if not resolved.is_dir():
            raise ValueError(f"workspace folder does not exist: {item!r}")
        if str(resolved) not in refs:
            refs.append(str(resolved))
    if len(refs) > _MAX_WORKSPACES:
        raise ValueError(f"at most {_MAX_WORKSPACES} workspace folders are allowed")
    return refs


class ManageProjectsTool(Tool):
    """Create and archive Projects for the owner from the Kohaku Home conversation.

    Only record-keeping changes live here. Starting, steering or queueing work in
    another session still goes through ``manage_chats`` and the owner's
    confirmation card, because those actions touch workspaces and other sessions.
    """

    def __init__(
        self,
        *,
        mutations: ProjectsMutationService,
        projection: ProjectsReadProjection,
        home_session_key: str | Callable[[], str | None],
    ) -> None:
        self._mutations = mutations
        self._projection = projection
        self._home_session_key = home_session_key

    @property
    def name(self) -> str:
        return MANAGE_PROJECTS_TOOL_NAME

    @property
    def description(self) -> str:
        return (
            "Create, archive, or unarchive a Project when the owner asks you to organize or "
            "clean up active work. A Project groups active/linked sessions and tracks their "
            "live progress. For future ideas, backlog items, or reminders, save them as Board "
            "Notes (notes tool). Check lookup_project_work "
            "first so you do not create a duplicate. Archiving hides a finished or unwanted "
            "Project from the active board without deleting its history, and unarchive_project "
            "restores it. To link a standalone chat, use link_session with project_id and the "
            "@handle from list_sessions. Linking needs a card. Use manage_chats for other chat actions."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "create_project",
                        "archive_project",
                        "unarchive_project",
                        "link_session",
                    ],
                    "description": "create_project makes a new Project; archive_project hides "
                    "a Project from the active board without deleting its data; "
                    "unarchive_project restores an archived "
                    "Project. link_session proposes moving a chat into a Project.",
                },
                "name": {
                    "type": "string",
                    "description": "Project name (create_project).",
                },
                "purpose": {
                    "type": "string",
                    "description": "One or two sentences on why the Project exists (create_project).",
                },
                "primary_workspace": {
                    "type": "string",
                    "description": "Primary absolute folder path where this Project's deliverables "
                    "live (create_project). Optional when workspace_refs has a single folder.",
                },
                "workspace_refs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Absolute paths of existing folders the Project works in or "
                    "references (create_project). Omit to use the default workspace.",
                },
                "project_id": {
                    "type": "string",
                    "description": "Target Project ID (archive_project, "
                    "unarchive_project, link_session).",
                },
                "chat": {"type": "string", "description": "Exact @handle for link_session."},
            },
            "required": ["action"],
            "additionalProperties": False,
        }

    async def execute(self, **kwargs: Any) -> Any:
        req_ctx = current_request_context()
        home_key = _home_key(self._home_session_key)
        if not is_home_assistant_context(req_ctx, home_session_key=home_key):
            return ToolResult.error(
                f"Tool '{MANAGE_PROJECTS_TOOL_NAME}' is only available to the Kohaku Home "
                "main assistant."
            )
        action = kwargs.get("action")
        try:
            if action == "create_project":
                return await self._create_project(kwargs)
            if action == "archive_project":
                return await self._set_archived(kwargs, archived=True)
            if action == "unarchive_project":
                return await self._set_archived(kwargs, archived=False)
            if action == "link_session" and req_ctx and self._mutations.creation:
                return await self._mutations.creation.offer_management(
                    req_ctx, "link", _text(kwargs.get("chat"), limit=128),
                    project_id=_text(kwargs.get("project_id"), limit=128),
                )
        except ValueError as exc:
            return ToolResult.error(f"Error: {exc}")
        except (WorkStoreError, sqlite3.Error, OSError) as exc:
            return ToolResult.error(f"Projects update failed: {exc}")
        return ToolResult.error(
            "Error: action must be 'create_project', 'archive_project', "
            "'unarchive_project', or 'link_session'"
        )

    async def _existing_project_named(self, name: str) -> dict[str, str] | None:
        wanted = name.casefold()
        cursor: str | None = None
        for _ in range(5):
            page = await self._projection.overview(
                limit=MAX_OVERVIEW_LIMIT, cursor=cursor, include_archived=False
            )
            for project in page.projects:
                if project.name.strip().casefold() == wanted:
                    return {"id": project.id, "name": project.name}
            if page.next_cursor is None:
                return None
            cursor = page.next_cursor
        return None

    async def _create_project(self, kwargs: dict[str, Any]) -> str | ToolResult:
        name = _text(kwargs.get("name"), limit=_MAX_NAME_CHARS)
        if not name:
            raise ValueError("create_project needs a name")
        purpose = _text(kwargs.get("purpose"), limit=_MAX_TEXT_CHARS)
        primary = _single_workspace(kwargs.get("primary_workspace"), field_name="primary_workspace")
        refs = _workspace_refs(kwargs.get("workspace_refs"))
        if primary is not None and primary not in refs:
            refs = [primary, *refs]
        if len(refs) > _MAX_WORKSPACES:
            raise ValueError(f"at most {_MAX_WORKSPACES} workspace folders are allowed")

        existing = await self._existing_project_named(name)
        if existing is not None:
            return ToolResult.error(
                f"Error: a Project named {existing['name']!r} already exists "
                f"(project_id={existing['id']}). Use that Project, or pick another name."
            )

        created = await self._mutations.create_project(
            operation_id=f"home-{uuid.uuid4().hex}",
            name=name,
            purpose=purpose,
            primary_workspace=primary,
            workspace_refs=refs,
        )
        project = cast(dict[str, Any], created["project"])
        return json.dumps(
            {
                "created": True,
                "project": {
                    "id": project["id"],
                    "name": project.get("name"),
                    "purpose": project.get("purpose"),
                    "primary_workspace": project.get("primary_workspace"),
                    "workspace_refs": project.get("workspace_refs"),
                },
            },
            ensure_ascii=False,
        )

    async def _set_archived(self, kwargs: dict[str, Any], *, archived: bool) -> str:
        action_name = "archive_project" if archived else "unarchive_project"
        project_id = _text(kwargs.get("project_id"), limit=128)
        if not project_id:
            raise ValueError(f"{action_name} needs a project_id")
        detail = await self._projection.detail(project_id, include_history=False)
        if detail is None:
            raise ValueError(f"no Project with id {project_id!r}")
        response = await self._mutations.archive_project(
            operation_id=f"home-{uuid.uuid4().hex}",
            project_id=project_id,
            archived=archived,
            expected_revision=detail.project.revision,
        )
        project = cast(dict[str, Any], response["project"])
        changed = bool(response.get("changed"))
        result: dict[str, Any] = {
            "archived": bool(project.get("archived")),
            "changed": changed,
            "project": {
                "id": project.get("id"),
                "name": project.get("name"),
                "archived": bool(project.get("archived")),
                "revision": project.get("revision"),
            },
        }
        if not changed:
            result["already_archived" if archived else "already_active"] = True
        return json.dumps(result, ensure_ascii=False)

__all__ = ["ManageProjectsTool"]
