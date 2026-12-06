"""Exercise artifact publication through tool execution and saved chat history."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote, urlencode

import pytest
from websockets.datastructures import Headers
from websockets.http11 import Request

from kohaku.agent.hook import AgentHookContext
from kohaku.agent.progress_hook import AgentProgressHook
from kohaku.agent.tools.context import RequestContext, ToolContext, request_context
from kohaku.agent.tools.execution import execute_tool_calls
from kohaku.agent.tools.filesystem import ListDirTool, ReadFileTool
from kohaku.agent.tools.publish_artifact import PublishArtifactTool
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.attachments.lifecycle import prune_unreferenced_result
from kohaku.attachments.store import AttachmentStore
from kohaku.bus.outbound_events import ProgressEvent
from kohaku.bus.queue import MessageBus
from kohaku.channels.websocket.runtime import WebSocketConfig
from kohaku.config.loader import get_config_path, set_config_path
from kohaku.config.schema import ToolsConfig
from kohaku.events import EventSink
from kohaku.providers.base import ToolCallRequest
from kohaku.session.manager import SessionManager
from kohaku.utils.artifacts import (
    MAX_SESSION_ARTIFACT_BYTES,
    ArtifactError,
    store_session_artifact,
)
from kohaku.webui.gateway_services import build_gateway_services
from kohaku.webui.session_artifacts import collect_session_artifacts, resolve_session_artifact_path
from kohaku.webui.transcript import (
    append_transcript_object,
    delete_webui_transcript,
    read_transcript_lines,
)

OWNER = "websocket:artifact-owner"
OTHER = "websocket:other-chat"


@pytest.fixture
def artifact_env(tmp_path):
    previous = get_config_path()
    set_config_path(tmp_path / "config.json")
    try:
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        media = tmp_path / "media"
        yield workspace, AttachmentStore(media / "attachments", media_root=media)
    finally:
        set_config_path(previous)


@pytest.mark.parametrize("field", ["filename", "slug"])
@pytest.mark.parametrize("name", ["../escape.md", "bad\x00name", "a" * 4096])
def test_invalid_artifact_names(artifact_env, field, name):
    _, store = artifact_env
    with pytest.raises(ArtifactError):
        store_session_artifact(
            session_key=OWNER, kind="plan", title="Plan", content="Plan", **{field: name},
        )
    assert list(store.media_root.glob("session-artifacts/**/*")) == []


def test_atomic_replacement_and_custody(artifact_env, monkeypatch):
    _, store = artifact_env
    first = store_session_artifact(
        session_key=OWNER, kind="plan", title="Plan", content="Café", slug="report",
    )
    path = Path(first["path"])
    assert path == store.media_root / "session-artifacts" / SessionManager.storage_key(OWNER) / "report.md"
    assert path.read_bytes() == "Café".encode("utf-8")
    assert [(row["path"], row["sha256"]) for row in store.custody.records("pending")] == [
        (str(path), hashlib.sha256("Café".encode("utf-8")).hexdigest()),
    ]

    replace = os.replace

    def fail_file_replace(src, dst, *args, **kwargs):
        if Path(dst).name == path.name:
            raise OSError("test replacement failure")
        return replace(src, dst, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_file_replace)
        with pytest.raises(OSError, match="test replacement failure"):
            store_session_artifact(
                session_key=OWNER, kind="plan", title="Revised", content="New",
                artifact_id=first["id"],
            )
    assert path.read_bytes() == "Café".encode("utf-8")
    assert [(row["path"], row["sha256"]) for row in store.custody.records("pending")] == [
        (str(path), hashlib.sha256("Café".encode("utf-8")).hexdigest()),
    ]

    revised = store_session_artifact(
        session_key=OWNER, kind="plan", title="Revised", content="New", artifact_id=first["id"],
    )
    assert revised["id"] == first["id"] and revised["path"] == str(path)
    assert path.read_text() == "New"
    assert [(row["path"], row["sha256"]) for row in store.custody.records("pending")] == [
        (str(path), hashlib.sha256(b"New").hexdigest()),
    ]


@pytest.mark.asyncio
async def test_publish_tool_transcript_preview_and_retention(artifact_env, tmp_path):
    workspace, store = artifact_env
    sessions = SessionManager(workspace, sessions_root=tmp_path / "sessions")
    tool = PublishArtifactTool.create(ToolContext(
        config=ToolsConfig(restrict_to_workspace=True), workspace=str(workspace),
    ))
    registry = ToolRegistry()
    registry.register(tool)

    async def publish(session_key, **args):
        call = ToolCallRequest(f"call-{len(read_transcript_lines(session_key))}", tool.name, args)

        async def save(event):
            if isinstance(event, ProgressEvent) and event.tool_events:
                append_transcript_object(session_key, {
                    "event": "message", "kind": "progress", "tool_events": event.tool_events,
                })

        context = AgentHookContext(iteration=0, messages=[], tool_calls=[call])
        hook = AgentProgressHook(EventSink(save))
        with request_context(RequestContext(
            channel="websocket", chat_id=session_key.split(":", 1)[1], session_key=session_key,
            media_root=store.media_root,
        )):
            context.tool_results, context.tool_events = await execute_tool_calls(
                registry, [call], concurrent=False, external_lookup_counts={},
                workspace_violation_counts={}, hook=hook, context=context,
            )
            await hook.after_iteration(context)
        return context.tool_events[0]["status"], context.tool_results[0]

    for kind in ("plan", "document"):
        status, result = await publish(OWNER, kind=kind, title=kind.title(), content="Café")
        assert status == "ok"
        payload = json.loads(result)
        path = Path(payload["path"])
        assert payload["kind"] == kind and payload["title"] == kind.title()
        assert path.parent == store.media_root / "session-artifacts" / SessionManager.storage_key(OWNER)
        assert path.suffix == ".md" and path.read_bytes() == "Café".encode("utf-8")

    status, result = await publish(OWNER, kind="document", title="Report", filename="report.json", content="{}")
    assert status == "ok"
    first = json.loads(result)
    managed = Path(first["path"])
    before = next(item for item in collect_session_artifacts(read_transcript_lines(OWNER)) if item["id"] == first["id"])
    for selector in ({"filename": "report.json"}, {"artifact_id": first["id"]}):
        await asyncio.sleep(0.002)
        status, result = await publish(OWNER, kind="document", title="Revised", content='{"ok":true}', **selector)
        assert status == "ok"
        revised = json.loads(result)
        assert revised["id"] == first["id"] and revised["path"] == first["path"]
        assert managed.read_text() == '{"ok":true}'
    records = read_transcript_lines(OWNER)
    indexed = collect_session_artifacts(records)
    matching = [item for item in indexed if item["id"] == first["id"]]
    assert len(matching) == 1
    assert matching[0]["title"] == "Revised"
    assert matching[0]["createdAt"] == before["createdAt"]
    assert matching[0]["updatedAt"] > before["updatedAt"]
    assert records[-1]["tool_events"][0]["session_artifacts"][0]["id"] == first["id"]

    existing = workspace / "workspace-report.txt"
    existing.write_text("Workspace report")
    status, result = await publish(OWNER, kind="document", title="Workspace", path=existing.name)
    assert status == "ok"
    assert json.loads(result)["path"] == str(existing)
    assert existing.read_text() == "Workspace report"
    assert not list(store.media_root.rglob(existing.name))
    unauthorized = tmp_path / "outside.txt"
    unauthorized.write_text("Outside")
    for path in (workspace, unauthorized):
        assert (await publish(OWNER, kind="document", title="Denied", path=str(path)))[0] == "error"

    assert (await publish(OTHER, kind="document", title="Denied", path=str(managed)))[0] == "error"
    # Even an incorrect cross-session reference in saved history grants no access.
    append_transcript_object(OTHER, records[-1])
    other_indexed = collect_session_artifacts(read_transcript_lines(OTHER))
    for key, entries, expected in ((OWNER, indexed, managed), (OTHER, other_indexed, None)):
        assert resolve_session_artifact_path(
            entries, str(managed), media_root=store.media_root, session_key=key,
        ) == expected

    services = build_gateway_services(
        config=WebSocketConfig(host="127.0.0.1", port=29998, path="/"),
        bus=MessageBus(), session_manager=sessions, static_dist_path=None, workspace_path=workspace,
        default_restrict_to_workspace=True, runtime_model_name=None, runtime_surface="webui",
        runtime_capabilities_overrides=None,
    )
    token = services.tokens.issue_api_token(60)
    headers = Headers([("Authorization", f"Bearer {token}")])
    connection = SimpleNamespace(remote_address=("127.0.0.1", 49200))
    for key, expected_status in ((OWNER, 200), (OTHER, 403)):
        encoded = quote(key, safe="")
        preview = Request(f"/api/sessions/{encoded}/file-preview?{urlencode({'path': str(managed)})}", headers)
        response = services.http._handle_file_preview(connection, preview, encoded)
        assert response.status_code == expected_status
        listing = Request(f"/api/sessions/{encoded}/artifacts", headers)
        response = await services.http._handle_session_artifacts(listing, encoded)
        assert response.status_code == 200
        artifacts = json.loads(response.body)["artifacts"]
        if key == OWNER:
            assert any(item["id"] == first["id"] and item["path"] == first["path"] for item in artifacts)
        else:
            assert artifacts == []

    assert store.custody.records("pending") == []
    delete_webui_transcript(OTHER)
    retained = prune_unreferenced_result(store, tmp_path / "sessions", grace_seconds=0)
    assert retained.evidence_complete, retained.reasons
    assert retained.removed == [] and managed.is_file() and existing.is_file()
    assert delete_webui_transcript(OWNER)
    reclaimed = prune_unreferenced_result(store, tmp_path / "sessions", grace_seconds=0)
    assert reclaimed.evidence_complete, reclaimed.reasons
    assert managed in reclaimed.removed and not managed.exists()
    assert existing.read_text() == "Workspace report"


def test_store_session_artifact_rejects_oversize_content(artifact_env):
    _, store = artifact_env
    with pytest.raises(ArtifactError, match="exceeds"):
        store_session_artifact(
            session_key=OWNER,
            kind="document",
            title="Too big",
            content="a" * (MAX_SESSION_ARTIFACT_BYTES + 1),
            media_root=store.media_root,
        )
    assert list(store.media_root.glob("session-artifacts/**/*")) == []


def test_filesystem_tools_block_cross_session_artifact_reads_and_listings(artifact_env):
    workspace, store = artifact_env
    saved = store_session_artifact(
        session_key=OWNER,
        kind="plan",
        title="Private Plan",
        content="secret owner plan",
        slug="private-plan",
        media_root=store.media_root,
    )
    owner_file = Path(saved["path"])
    owner_dir = owner_file.parent
    artifacts_root = store.media_root / "session-artifacts"

    ctx = ToolContext(config=ToolsConfig(restrict_to_workspace=True), workspace=str(workspace))
    reader = ReadFileTool.create(ctx)
    lister = ListDirTool.create(ctx)

    with request_context(RequestContext(
        channel="websocket", chat_id="artifact-owner", session_key=OWNER,
        media_root=store.media_root,
    )):
        assert reader.resolve_read_path(str(owner_file)) == owner_file
        assert lister._resolve_read(str(owner_dir)) == owner_dir
        with pytest.raises(PermissionError, match="session artifacts"):
            lister._resolve_read(str(artifacts_root))

    with request_context(RequestContext(
        channel="websocket", chat_id="other-chat", session_key=OTHER,
        media_root=store.media_root,
    )):
        with pytest.raises(PermissionError, match="session artifacts"):
            reader.resolve_read_path(str(owner_file))
        with pytest.raises(PermissionError, match="session artifacts"):
            lister._resolve_read(str(owner_dir))
        with pytest.raises(PermissionError, match="session artifacts"):
            lister._resolve_read(str(artifacts_root))
