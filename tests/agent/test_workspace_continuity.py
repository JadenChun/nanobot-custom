"""Behavioral tests for Project Workspace Continuity (Slices 1 & 2)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from kohaku.agent.context import ContextBuilder
from kohaku.agent.loop import AgentLoop
from kohaku.agent.tools.context import RequestContext, request_context
from kohaku.agent.tools.filesystem import WriteFileTool
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import DeliveryTarget, TurnRequest, TurnSource
from kohaku.bus.events import InboundMessage
from kohaku.context.project_docs import discover_project_instructions
from kohaku.context.workspace_guidance import (
    SHARED_WORKSPACE_FILE_GUIDANCE,
    WORKSPACE_CONTINUITY_SOURCE,
)
from kohaku.projects import store as projects_store_mod
from kohaku.projects.assistant_tools import LookupProjectWorkTool, ManageChatsTool
from kohaku.projects.context_provider import (
    build_project_root_resolver,
    build_projects_runtime_context_provider,
)
from kohaku.projects.creation import ProjectCreation, _Draft
from kohaku.projects.lifecycle import LaunchHeldError
from kohaku.projects.models import SourceOrigin
from kohaku.projects.projection import ProjectsReadProjection
from kohaku.projects.store import CURRENT_SCHEMA_VERSION, WorkStore
from kohaku.providers.base import LLMResponse, ToolCallRequest
from kohaku.security.workspace_access import (
    WORKSPACE_SCOPE_METADATA_KEY,
    WorkspaceScopeError,
    WorkspaceScopeResolver,
    bind_workspace_scope,
    build_workspace_scope,
    reset_workspace_scope,
    validate_workspace_scope_payload,
)
from kohaku.session.manager import Session, SessionManager
from kohaku.webui.workspaces import WebUIWorkspaceController
from tests.agent.test_migration_engine import ScriptedProvider
from tests.agent.test_migration_engine import engine_config as engine_config
from tests.agent.test_migration_source_engine import upgrade


def _home_request_ctx(home_key: str, text: str = "continue project") -> RequestContext:
    return RequestContext(
        channel="websocket",
        chat_id="home",
        session_key=home_key,
        original_user_text=text,
        persistent_session=True,
        source_state=SourceOrigin(
            store_identity="owner-store",
            session_key=home_key,
            incarnation="inc-1",
            generation=0,
        ),
    )


@pytest.mark.asyncio
async def test_split_folder_project_requires_disambiguation_and_respects_primary_workspace(
    tmp_path: Path,
) -> None:
    agent_home = tmp_path / "agent-home"
    local_gen = tmp_path / "local-gen"
    agent_home.mkdir()
    local_gen.mkdir()
    (agent_home / "plan.md").write_text("HOME COPY (stale)", encoding="utf-8")
    (local_gen / "plan.md").write_text("LOCAL GEN APPROVED PLAN", encoding="utf-8")

    store = WorkStore(tmp_path / "work.db", owner_store_id="owner-store")
    await store.initialize()

    # Legacy/ambiguous multi-folder project with no primary_workspace set:
    ambiguous = await store.create_project(
        name="Sena",
        purpose="Video generation",
        workspace_refs=[str(agent_home), str(local_gen)],
    )
    assert ambiguous.primary_workspace is None
    assert ambiguous.resolved_primary_workspace is None
    assert ambiguous.workspace_refs == [str(agent_home), str(local_gen)]

    # Single-folder project automatically sets primary_workspace unambiguously.
    single = await store.create_project(
        name="SingleRepo",
        workspace_refs=[str(local_gen)],
    )
    assert single.primary_workspace == str(local_gen)
    assert single.resolved_primary_workspace == str(local_gen)
    assert single.reference_workspaces == []

    # Home context provider surfaces unset primary vs competing folders.
    projection = ProjectsReadProjection(store)
    provider = build_projects_runtime_context_provider(
        work_store=store,
        projection=projection,
        home_session_key_provider=lambda: "websocket:home",
    )
    home_block = await provider(_home_request_ctx("websocket:home", "Sena"))
    assert home_block is not None
    assert "Primary_Workspace: unset" in home_block.content
    assert str(agent_home) in home_block.content
    assert str(local_gen) in home_block.content

    # lookup_project_work distinguishes primary_workspace from reference_workspaces.
    lookup = LookupProjectWorkTool(
        work_store=store,
        projection=projection,
        home_session_key="websocket:home",
    )
    with request_context(_home_request_ctx("websocket:home", "Sena")):
        raw_lookup = await lookup.execute(project_id=ambiguous.id)
    parsed = json.loads(raw_lookup)
    assert parsed["matches"][0]["primary_workspace"] is None
    assert parsed["matches"][0]["reference_workspaces"] == [str(agent_home), str(local_gen)]

    # ManageChatsTool refuses to infer folder from list order when ambiguous.
    sessions = SessionManager(agent_home, sessions_root=tmp_path / "sessions")
    offered: list[object] = []
    fake_creation = SimpleNamespace(
        store=store,
        sessions=sessions,
        runtime=SimpleNamespace(config=SimpleNamespace(model_presets={}, agents=SimpleNamespace(defaults=SimpleNamespace(model="gpt-4o", provider="openai", reasoning_effort=None)))),
        offer=AsyncMock(side_effect=lambda proposal, _origin: (offered.append(proposal), SimpleNamespace(model_dump_json=lambda: json.dumps({"folder": proposal.workspace_scope.folder_path})))[1]),
    )
    manage_chats = ManageChatsTool(
        home_session_key="websocket:home",
        creation=fake_creation,  # type: ignore[arg-type]
    )
    with request_context(_home_request_ctx("websocket:home")):
        err = await manage_chats.execute(
            action="start",
            project_id=ambiguous.id,
            title="Sena v17",
            message="Update plan.md",
            summary="Update Sena plan",
        )
    assert getattr(err, "is_error", False) is True
    assert "multiple folders" in str(err)
    assert str(agent_home) in str(err)
    assert str(local_gen) in str(err)
    assert offered == []

    # Setting primary_workspace to local_gen (even while agent_home remains a reference)
    # routes new chats and writes unambiguously to local_gen.
    updated = await store.update_project(
        ambiguous.id,
        expected_revision=ambiguous.revision,
        primary_workspace=str(local_gen),
    )
    assert updated.resolved_primary_workspace == str(local_gen)
    assert updated.reference_workspaces == [str(agent_home)]

    # Verify relative write lands in primary folder, leaving agent_home untouched.
    scope = build_workspace_scope(updated.resolved_primary_workspace, "restricted")
    writer_tool = WriteFileTool(workspace=agent_home, restrict_to_workspace=True)
    token = bind_workspace_scope(scope)
    try:
        res = await writer_tool.execute(path="deliverable.md", content="APPROVED OUTPUT")
        assert not getattr(res, "is_error", False)
    finally:
        reset_workspace_scope(token)

    assert (local_gen / "deliverable.md").read_text(encoding="utf-8") == "APPROVED OUTPUT"
    assert not (agent_home / "deliverable.md").exists()


@pytest.mark.asyncio
async def test_work_store_migrates_v13_to_v14_preserving_legacy_multi_ref_ambiguity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = tmp_path / "work.db"
    folder_a = str(tmp_path / "a")
    folder_b = str(tmp_path / "b")
    with monkeypatch.context() as patch:
        patch.setattr(projects_store_mod, "CURRENT_SCHEMA_VERSION", 13)
        old = WorkStore(db_path, owner_store_id="owner-store")
        created = await old.create_project(
            name="LegacySplit",
            workspace_refs=[folder_a, folder_b],
        )

    upgraded = WorkStore(db_path, owner_store_id="owner-store")
    assert await upgraded.initialize() == CURRENT_SCHEMA_VERSION
    loaded = await upgraded.get_project(created.id)
    assert loaded is not None
    assert loaded.primary_workspace is None
    assert loaded.resolved_primary_workspace is None
    assert loaded.workspace_refs == [folder_a, folder_b]


def test_workspace_scope_rejects_stale_client_metadata_and_preserves_project_root(
    tmp_path: Path,
) -> None:
    agent_home = tmp_path / "agent-home"
    project_root = tmp_path / "local-gen"
    task_dir = project_root / "sena-umbrella-tilt"
    other_dir = tmp_path / "other"
    for folder in (agent_home, task_dir, other_dir):
        folder.mkdir(parents=True)

    # Validate project_root round-trip & containment guard.
    scope = validate_workspace_scope_payload(
        {
            "project_path": str(task_dir),
            "project_root": str(project_root),
            "access_mode": "restricted",
        },
        default_workspace=agent_home,
        default_restrict_to_workspace=True,
    )
    assert scope.project_path == task_dir.resolve()
    assert scope.project_root == project_root.resolve()
    assert scope.metadata() == {
        "project_path": str(task_dir.resolve()),
        "access_mode": "restricted",
        "project_root": str(project_root.resolve()),
    }

    with pytest.raises(WorkspaceScopeError, match="contain project_path"):
        validate_workspace_scope_payload(
            {
                "project_path": str(task_dir),
                "project_root": str(other_dir),
                "access_mode": "restricted",
            },
            default_workspace=agent_home,
            default_restrict_to_workspace=True,
        )

    # Resumed session retains saved folder against stale message_metadata reset.
    resolver = WorkspaceScopeResolver(agent_home, default_restrict_to_workspace=True)
    saved_session_meta = {WORKSPACE_SCOPE_METADATA_KEY: scope.metadata()}
    stale_msg_meta = {
        WORKSPACE_SCOPE_METADATA_KEY: {
            "project_path": str(agent_home),
            "access_mode": "restricted",
        }
    }
    resolved = resolver.for_turn(
        channel="websocket",
        message_metadata=stale_msg_meta,
        session_metadata=saved_session_meta,
    )
    assert resolved.project_path == task_dir.resolve()
    assert resolved.project_root == project_root.resolve()

    # persist_message_scope refuses to overwrite saved folder with stale message metadata.
    session = Session("websocket:sena")
    session.metadata[WORKSPACE_SCOPE_METADATA_KEY] = dict(scope.metadata())
    stale_msg = InboundMessage(
        channel="websocket",
        sender_id="user",
        chat_id="sena",
        content="continue",
        metadata=dict(stale_msg_meta),
    )
    resolver.persist_message_scope(session, stale_msg)
    assert session.metadata[WORKSPACE_SCOPE_METADATA_KEY]["project_path"] == str(task_dir.resolve())


def test_non_managed_workspace_controller_fails_closed_when_saved_folder_missing(
    tmp_path: Path,
) -> None:
    agent_home = tmp_path / "agent-home"
    saved_project = tmp_path / "saved-project"
    agent_home.mkdir()
    saved_project.mkdir()

    sessions = SessionManager(agent_home, sessions_root=tmp_path / "sessions")
    controller = WebUIWorkspaceController(
        session_manager=sessions,
        default_workspace=agent_home,
        default_restrict_to_workspace=True,
    )
    scope = build_workspace_scope(saved_project, "restricted", source_channel="websocket")
    controller.persist_scope("chat-1", scope, create_if_absent=True)

    # Remove the saved folder on disk; message admission must fail closed, never fall back.
    saved_project.rmdir()
    with pytest.raises(WorkspaceScopeError, match="missing or unavailable") as exc_info:
        controller.scope_for_message(
            {"content": "write notes.md"},
            chat_id="chat-1",
            chat_running=False,
            controls_available=True,
        )
    assert exc_info.value.status == 409
    assert str(saved_project.resolve()) in exc_info.value.message


def test_non_git_project_root_instruction_discovery_and_git_boundary(tmp_path: Path) -> None:
    agent_home = tmp_path / "agent-home"
    agent_home.mkdir()
    (tmp_path / "AGENTS.md").write_text("UNRELATED PARENT RULE", encoding="utf-8")

    # Non-Git project with root + task subfolder.
    project_root = tmp_path / "local-gen"
    task_dir = project_root / "sena-umbrella-tilt"
    task_dir.mkdir(parents=True)
    (project_root / "AGENTS.md").write_text("PROJECT ROOT RULE", encoding="utf-8")
    (task_dir / "AGENTS.md").write_text("TASK LEAF RULE", encoding="utf-8")

    combined = discover_project_instructions(agent_home, task_dir, project_root=project_root)
    assert combined.index("PROJECT ROOT RULE") < combined.index("TASK LEAF RULE")
    assert "UNRELATED PARENT RULE" not in combined

    parent_only = discover_project_instructions(
        agent_home, task_dir, project_root=project_root, exclude_leaf=True,
    )
    assert "PROJECT ROOT RULE" in parent_only
    assert "TASK LEAF RULE" not in parent_only
    assert "UNRELATED PARENT RULE" not in parent_only

    # Git repository preserves Git boundary and excludes parent outside .git.
    repo_root = project_root / "git-repo"
    repo_sub = repo_root / "pkg"
    (repo_root / ".git").mkdir(parents=True)
    repo_sub.mkdir(parents=True)
    (repo_root / "AGENTS.md").write_text("GIT ROOT RULE", encoding="utf-8")
    (repo_sub / "AGENTS.md").write_text("GIT SUB RULE", encoding="utf-8")

    git_combined = discover_project_instructions(agent_home, repo_sub, project_root=project_root)
    assert git_combined.index("GIT ROOT RULE") < git_combined.index("GIT SUB RULE")
    assert "PROJECT ROOT RULE" not in git_combined

    # ContextBuilder surfaces both Project root and Working directory and refreshes on project_root change.
    builder = ContextBuilder(agent_home)
    session = Session("websocket:sena")
    prompt_without_root = builder.compile_system_prompt(workspace=task_dir, session=session)
    assert "PROJECT ROOT RULE" not in prompt_without_root.full_system_text
    assert "TASK LEAF RULE" in prompt_without_root.full_system_text

    prompt_with_root = builder.compile_system_prompt(
        workspace=task_dir, project_root=project_root, session=session,
    )
    assert f"Project root: {project_root.resolve()}" in prompt_with_root.full_system_text
    assert f"Working directory: {task_dir.resolve()}" in prompt_with_root.full_system_text
    assert "PROJECT ROOT RULE" in prompt_with_root.full_system_text
    assert "TASK LEAF RULE" in prompt_with_root.full_system_text


@pytest.mark.asyncio
async def test_shared_workspace_continuity_across_native_and_external_harness_and_missing_folder(
    engine_config,
    tmp_path: Path,
) -> None:
    agent_home = engine_config.workspace_path
    project_root = tmp_path / "local-gen"
    task_dir = project_root / "sena-umbrella-tilt"
    task_dir.mkdir(parents=True)
    (project_root / "AGENTS.md").write_text("SENA ROOT INSTRUCTIONS", encoding="utf-8")
    (task_dir / "AGENTS.md").write_text("SENA TASK INSTRUCTIONS", encoding="utf-8")
    (agent_home / "shot_plan.md").write_text("WRONG HOME COPY", encoding="utf-8")
    (task_dir / "shot_plan.md").write_text("APPROVED OPENING: tilt up", encoding="utf-8")

    # Scripted native turns: turn 1 reads & updates shot_plan.md; turn 2 reads updated file.
    provider = ScriptedProvider([
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(id="tc1", name="read_file", arguments={"path": "shot_plan.md"}),
                ToolCallRequest(
                    id="tc2",
                    name="write_file",
                    arguments={"path": "shot_plan.md", "content": "APPROVED OPENING: tilt up v2"},
                ),
            ],
        ),
        LLMResponse(content="Updated shot_plan.md"),
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(id="tc3", name="read_file", arguments={"path": "shot_plan.md"}),
            ],
        ),
        LLMResponse(content="Verified v2"),
    ])
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    tools = loop.tools

    scope = build_workspace_scope(
        task_dir, "restricted", source_channel="websocket", project_root=project_root,
    )
    key = "websocket:sena-continuity"
    loop.sessions.upsert_session_metadata(
        key,
        {"webui": True, WORKSPACE_SCOPE_METADATA_KEY: scope.metadata()},
        create_if_absent=True,
    )
    try:
        # Turn 1: native turn gets workspace_continuity block + writes to task_dir, not agent_home.
        req_ctx = RequestContext(
            channel="websocket",
            chat_id="sena-continuity",
            session_key=key,
            original_user_text="update shot_plan.md",
            workspace=task_dir,
            workspace_scope=scope,
            persistent_session=True,
        )
        native_blocks = await loop._resolve_runtime_context_for_request(
            req_ctx, tools, include_routing_context=True,
        )
        continuity_native = [b for b in native_blocks if b.source == WORKSPACE_CONTINUITY_SOURCE]
        assert len(continuity_native) == 1
        assert str(task_dir.resolve()) in continuity_native[0].content
        assert str(project_root.resolve()) in continuity_native[0].content
        assert "Inspect the active folder and its instructions" in continuity_native[0].content

        # External harness resolution receives the same guidance PLUS non-Git parent AGENTS.md.
        ext_blocks = await loop._resolve_runtime_context_for_request(
            req_ctx,
            tools,
            include_routing_context=True,
            include_external_parent_instructions=True,
            resolved_project_root=project_root,
        )
        continuity_ext = [b for b in ext_blocks if b.source == WORKSPACE_CONTINUITY_SOURCE]
        assert len(continuity_ext) == 1
        assert "SENA ROOT INSTRUCTIONS" in continuity_ext[0].content
        assert "SENA TASK INSTRUCTIONS" not in continuity_ext[0].content
        for line in SHARED_WORKSPACE_FILE_GUIDANCE.splitlines():
            assert line in continuity_ext[0].content

        # Execute Turn 1 and Turn 2 through AgentLoop; verify disk effects stay in task_dir.
        first = await loop.execute_turn(TurnRequest(
            content="Update shot_plan.md",
            session_key=key,
            route=DeliveryTarget(channel="websocket", chat_id="sena-continuity"),
            source=TurnSource.DIRECT,
        ))
        assert first.final_content == "Updated shot_plan.md"
        assert (task_dir / "shot_plan.md").read_text(encoding="utf-8") == "APPROVED OPENING: tilt up v2"
        assert (agent_home / "shot_plan.md").read_text(encoding="utf-8") == "WRONG HOME COPY"

        second = await loop.execute_turn(TurnRequest(
            content="Read shot_plan.md again",
            session_key=key,
            route=DeliveryTarget(channel="websocket", chat_id="sena-continuity"),
            source=TurnSource.DIRECT,
        ))
        assert second.final_content == "Verified v2"
        # Confirm second turn read the updated file in task_dir (not stale agent_home copy).
        last_messages = (
            provider.calls[-1]["messages"]
            if isinstance(provider.calls[-1], dict)
            else provider.calls[-1][0]
        )
        tool_msgs = [m for m in last_messages if isinstance(m, dict) and m.get("role") == "tool"]
        assert any("APPROVED OPENING: tilt up v2" in str(m.get("content", "")) for m in tool_msgs)
    finally:
        await loop.aclose()


@pytest.mark.asyncio
async def test_project_root_resolver_resolves_linked_project_primary_folder(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "local-gen"
    task_dir = project_root / "sena-umbrella-tilt"
    task_dir.mkdir(parents=True)

    store = WorkStore(tmp_path / "work.db", owner_store_id="owner-store")
    await store.initialize()
    project = await store.create_project(
        name="Sena",
        primary_workspace=str(project_root),
        workspace_refs=[str(project_root)],
    )
    origin = SourceOrigin(
        store_identity="owner-store",
        session_key="websocket:sena-worker",
        incarnation="inc-1",
        generation=0,
    )
    await store.link_session(
        project_id=project.id,
        role="video-worker",
        origin=origin,
    )
    resolver = build_project_root_resolver(work_store=store)
    req_ctx = RequestContext(
        channel="websocket",
        chat_id="sena-worker",
        session_key="websocket:sena-worker",
        persistent_session=True,
        source_state=origin,
    )
    resolved_root = await resolver(req_ctx, task_dir)
    assert resolved_root == project_root.resolve()


@pytest.mark.asyncio
async def test_project_creation_prepare_rejects_ambiguous_multi_ref_project(
    tmp_path: Path,
) -> None:
    folder_a = tmp_path / "folder-a"
    folder_b = tmp_path / "folder-b"
    folder_a.mkdir()
    folder_b.mkdir()
    store = WorkStore(tmp_path / "work.db", owner_store_id="owner-store")
    await store.initialize()
    ambiguous = await store.create_project(
        name="Ambiguous",
        workspace_refs=[str(folder_a), str(folder_b)],
    )
    sessions = SessionManager(tmp_path / "home", sessions_root=tmp_path / "sessions")
    creation = object.__new__(ProjectCreation)
    creation.store = store
    creation.sessions = sessions

    draft = _Draft(
        operation_id="op-1",
        project_id=ambiguous.id,
        kind="session",
        workspace="",
    )
    with pytest.raises(LaunchHeldError, match="multiple folders and no primary folder"):
        await creation._prepare(ambiguous, draft)


@pytest.mark.asyncio
async def test_dynamic_external_harness_fails_closed_when_saved_folder_missing(
    engine_config,
    tmp_path: Path,
) -> None:
    saved_folder = tmp_path / "removed-project"
    saved_folder.mkdir()

    provider = ScriptedProvider([LLMResponse(content="should not run")])
    provider.external_harness = "antigravity_acp"
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    key = "websocket:ext-missing"
    upgrade(loop, key)
    scope = build_workspace_scope(
        saved_folder, "restricted", source_channel="websocket", preserve_path_identity=True,
    )
    loop.workspace_scopes = WorkspaceScopeResolver(
        default_workspace=engine_config.workspace_path,
        default_restrict_to_workspace=True,
        allow_missing_persisted=True,
    )
    loop.sessions.upsert_session_metadata(
        key,
        {"webui": True, WORKSPACE_SCOPE_METADATA_KEY: scope.metadata()},
        create_if_absent=True,
    )
    saved_folder.rmdir()

    try:
        result = await loop.execute_turn(TurnRequest(
            content="Edit plan.md",
            session_key=key,
            route=DeliveryTarget(channel="websocket", chat_id="ext-missing"),
            source=TurnSource.DIRECT,
        ))
        assert result.final_content is not None
        assert "missing or unavailable" in result.final_content
        assert str(saved_folder) in result.final_content
        assert provider.calls == []
    finally:
        await loop.aclose()

