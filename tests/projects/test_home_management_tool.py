"""Tests for the Kohaku Home ``manage_projects`` tool."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from kohaku.agent.tools.context import RequestContext, request_context
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.cli.gateway_runtime import attach_home_assistant_tools
from kohaku.projects.assistant_tools import MANAGE_PROJECTS_TOOL_NAME
from kohaku.projects.home_management_tool import ManageProjectsTool
from kohaku.projects.models import SourceOrigin
from kohaku.projects.mutations import ProjectsMutationService
from kohaku.projects.projection import ProjectsReadProjection
from kohaku.projects.store import WorkStore, WorkStoreError

HOME_KEY = "websocket:home"


async def _env(tmp_path: Path) -> tuple[WorkStore, ProjectsReadProjection, ProjectsMutationService]:
    store_id = hashlib.sha256(str(tmp_path.resolve()).encode()).hexdigest()
    store = WorkStore.for_runtime(tmp_path, owner_store_id=store_id)
    await store.initialize()
    return store, ProjectsReadProjection(store), ProjectsMutationService(store)


def _home_ctx() -> RequestContext:
    return RequestContext(channel="websocket", chat_id="home", session_key=HOME_KEY)


def _tool(projection: ProjectsReadProjection, mutations: ProjectsMutationService) -> ManageProjectsTool:
    return ManageProjectsTool(
        mutations=mutations, projection=projection, home_session_key=lambda: HOME_KEY
    )


async def test_home_creates_project_with_outcomes(tmp_path: Path) -> None:
    store, projection, mutations = await _env(tmp_path)
    workspace = tmp_path / "repo"
    workspace.mkdir()
    tool = _tool(projection, mutations)

    with request_context(_home_ctx()):
        raw = await tool.execute(
            action="create_project",
            name="Voice input",
            purpose="Ship live dictation in the composer.",
            workspace_refs=[str(workspace)],
            outcomes=[{"objective": "Live transcript", "criteria": "Text appears while speaking"}],
        )

    result = json.loads(str(raw))
    assert result["created"] is True
    project_id = result["project"]["id"]
    assert result["project"]["workspace_refs"] == [str(workspace.resolve())]
    assert [o["objective"] for o in result["outcomes"]] == ["Live transcript"]

    detail = await projection.detail(project_id)
    assert detail is not None
    assert detail.project.name == "Voice input"
    assert [o.objective for o in detail.project.outcomes] == ["Live transcript"]


async def test_home_adds_outcome_and_refuses_duplicate_name(tmp_path: Path) -> None:
    store, projection, mutations = await _env(tmp_path)
    tool = _tool(projection, mutations)

    with request_context(_home_ctx()):
        created = json.loads(str(await tool.execute(action="create_project", name="Docs")))
        project_id = created["project"]["id"]
        duplicate = await tool.execute(action="create_project", name="  docs ")
        added = json.loads(str(await tool.execute(
            action="add_outcome", project_id=project_id, objective="Refresh README",
        )))

    assert "already exists" in str(duplicate) and project_id in str(duplicate)
    assert added["outcome"]["objective"] == "Refresh README"
    overview = await projection.overview()
    assert [p.name for p in overview.projects] == ["Docs"]


async def test_home_rejects_missing_or_relative_workspace(tmp_path: Path) -> None:
    store, projection, mutations = await _env(tmp_path)
    tool = _tool(projection, mutations)

    with request_context(_home_ctx()):
        missing = await tool.execute(
            action="create_project", name="A", workspace_refs=[str(tmp_path / "nope")]
        )
        relative = await tool.execute(action="create_project", name="B", workspace_refs=["repo"])
        unknown = await tool.execute(action="add_outcome", project_id="proj_x", objective="x")

    assert "does not exist" in str(missing)
    assert "absolute path" in str(relative)
    assert "no active Project" in str(unknown)
    assert (await projection.overview()).projects == []


async def test_manage_projects_is_home_only(tmp_path: Path) -> None:
    store, projection, mutations = await _env(tmp_path)
    registry = ToolRegistry()
    attach_home_assistant_tools(
        registry,
        work_store=store,
        projection=projection,
        home_session_key_provider=lambda: HOME_KEY,
        mutations=mutations,
    )

    with request_context(_home_ctx()):
        names = {registry.schema_name(s) for s in registry.get_definitions()}
        assert MANAGE_PROJECTS_TOOL_NAME in names

    other = RequestContext(channel="websocket", chat_id="other", session_key="websocket:other")
    with request_context(other):
        names = {registry.schema_name(s) for s in registry.get_definitions()}
        assert MANAGE_PROJECTS_TOOL_NAME not in names
        result = await registry.execute(
            MANAGE_PROJECTS_TOOL_NAME, {"action": "create_project", "name": "Sneaky"}
        )
        assert "only available to the Kohaku Home main assistant" in str(result)

    assert (await projection.overview()).projects == []


async def test_repeated_outcomes_are_reused_not_duplicated(tmp_path: Path) -> None:
    _, projection, mutations = await _env(tmp_path)
    tool = _tool(projection, mutations)

    with request_context(_home_ctx()):
        created = json.loads(str(await tool.execute(
            action="create_project",
            name="Release",
            outcomes=[{"objective": "Write notes"}, {"objective": " write NOTES "}],
        )))
        project_id = created["project"]["id"]
        retry = json.loads(str(await tool.execute(
            action="add_outcome", project_id=project_id, objective="Write notes",
        )))

    assert [o["objective"] for o in created["outcomes"]] == ["Write notes"]
    assert retry["created"] is False and retry["already_existed"] is True
    assert retry["outcome"]["id"] == created["outcomes"][0]["id"]
    detail = await projection.detail(project_id)
    assert detail is not None
    assert [o.objective for o in detail.project.outcomes] == ["Write notes"]


async def test_outcome_failure_reports_the_created_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, projection, mutations = await _env(tmp_path)
    tool = _tool(projection, mutations)
    original = mutations.create_outcome
    calls = 0

    async def flaky(**kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise WorkStoreError("database is locked")
        return await original(**kwargs)

    monkeypatch.setattr(mutations, "create_outcome", flaky)
    with request_context(_home_ctx()):
        raw = await tool.execute(
            action="create_project",
            name="Migration",
            outcomes=[{"objective": "A"}, {"objective": "B"}, {"objective": "C"}],
        )

    result = json.loads(str(raw))
    assert result["created"] is True
    assert [o["objective"] for o in result["outcomes"]] == ["A"]
    assert result["failed_outcomes"] == ["B", "C"]
    assert "database is locked" in result["error"]
    assert "do not create the Project again" in result["next_step"]
    assert [p.name for p in (await projection.overview()).projects] == ["Migration"]


async def test_home_archives_and_unarchives_project(tmp_path: Path) -> None:
    _, projection, mutations = await _env(tmp_path)
    tool = _tool(projection, mutations)

    with request_context(_home_ctx()):
        created = json.loads(str(await tool.execute(action="create_project", name="Scratch")))
        project_id = created["project"]["id"]

        archived = json.loads(
            str(await tool.execute(action="archive_project", project_id=project_id))
        )
        repeat_archive = json.loads(
            str(await tool.execute(action="archive_project", project_id=project_id))
        )

    assert archived["archived"] is True and archived["changed"] is True
    assert repeat_archive["archived"] is True and repeat_archive["changed"] is False
    assert repeat_archive["already_archived"] is True
    assert (await projection.overview(include_archived=False)).projects == []
    all_projects = (await projection.overview(include_archived=True)).projects
    assert [(p.id, p.archived) for p in all_projects] == [(project_id, True)]

    with request_context(_home_ctx()):
        restored = json.loads(
            str(await tool.execute(action="unarchive_project", project_id=project_id))
        )
        repeat_restore = json.loads(
            str(await tool.execute(action="unarchive_project", project_id=project_id))
        )
        missing = await tool.execute(action="archive_project", project_id="proj_missing")

    assert restored["archived"] is False and restored["changed"] is True
    assert repeat_restore["archived"] is False and repeat_restore["changed"] is False
    assert repeat_restore["already_active"] is True
    assert "no Project with id" in str(missing)
    assert [p.id for p in (await projection.overview(include_archived=False)).projects] == [
        project_id
    ]


async def test_home_archives_and_restores_a_session(tmp_path: Path) -> None:
    store, projection, mutations = await _env(tmp_path)
    tool = _tool(projection, mutations)
    project = await store.create_project(name="Sample")
    link = await store.link_session(
        project_id=project.id, role="Drafting",
        origin=SourceOrigin(store_identity=store.owner_store_id, session_key="websocket:draft",
                            incarnation="inc", generation=0),
    )
    target = {"project_id": project.id, "assignment_id": link.id}
    with request_context(_home_ctx()):
        archived = json.loads(str(await tool.execute(action="archive_session", **target)))
        assert archived["archived"] is True and archived["changed"] is True
        detail = await projection.detail(project.id)
        assert detail is not None
        assert [row.assignment_id for row in detail.archived_sessions] == [link.id]
        restored = json.loads(str(await tool.execute(action="restore_session", **target)))
        assert restored["archived"] is False and restored["changed"] is True
        missing = await tool.execute(
            action="archive_session", project_id=project.id, assignment_id="asg_missing")
        incomplete = await tool.execute(action="archive_session", project_id=project.id)
    assert "no linked session" in str(missing)
    assert "needs a project_id and an assignment_id" in str(incomplete)
    refused = await tool.execute(action="archive_session", **target)
    assert "only available to the Kohaku Home" in str(refused)
