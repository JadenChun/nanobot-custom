"""Sandbox confines writes, while ordinary reads and commands remain usable."""
import sys
from pathlib import Path

import pytest

from kohaku.context_repo import ContextRepoManager, ResourceAccessPolicy
from kohaku.security.folder_grants import FolderGrantStore


def test_sandbox_reads_unlisted_paths_and_ignores_legacy_command_checkbox(tmp_path: Path):
    home, project, outside, readonly = (tmp_path / name for name in ("home", "project", "outside", "project/reference"))
    for path in (home, project, outside, readonly):
        path.mkdir(parents=True, exist_ok=True)
    store = FolderGrantStore(agent_home=home, instance_root=tmp_path / "instance", path=tmp_path / "instance/webui/folder-grants.json")
    store.upsert({"path": str(project), "file_access": "read_write", "commands": False}, expected_revision=0)
    store.upsert({"path": str(readonly), "file_access": "read_only", "commands": False}, expected_revision=1)
    policy = ResourceAccessPolicy(workspace=home, context_manager=ContextRepoManager(), folder_grants=store.view, restrict_to_workspace=True)
    policy.validate_path(outside / "readme", "read")
    policy.validate_path(outside, "list")
    policy.validate_path(outside, "exec")
    assert policy.validate_exec(f"cat {outside}/readme", project) is None
    policy.validate_path(project / "unmapped/file", "write")
    policy.validate_path(readonly, "exec")
    for path in (outside / "file", readonly / "file"):
        with pytest.raises(PermissionError):
            policy.validate_path(path, "write")
    with pytest.raises(PermissionError, match="private"):
        policy.validate_path(store.path, "read")


def test_sandbox_guidance_does_not_preload_unselected_folders(tmp_path):
    from kohaku.agent.context import ContextBuilder
    from kohaku.context_repo.catalog import RepositoryCatalog, RepositoryEntry
    home, documents, reference = (tmp_path / name for name in ("home", "documents", "documents/reference"))
    for path in (home, documents, reference):
        path.mkdir(parents=True, exist_ok=True)
    (reference / "unread.txt").write_text("CONTENTS_MUST_NOT_BE_PRELOADED")
    store = FolderGrantStore(agent_home=home, instance_root=tmp_path / "instance", path=tmp_path / "instance/webui/folder-grants.json")
    store.upsert({"path": str(documents), "file_access": "read_write", "commands": False}, expected_revision=0)
    policy = ResourceAccessPolicy(workspace=home, folder_grants=store.view)
    catalog = RepositoryCatalog(tmp_path / "instance/catalog")
    catalog.update(RepositoryEntry(name="documents", path=str(documents), purpose="OMIT_THIS_MAP_DESCRIPTION", agent_map=False))
    catalog.update(RepositoryEntry(name="reference", path=str(reference), purpose="Only navigation metadata"))
    builder = ContextBuilder(home, resource_policy=policy, folder_grants=store.view)
    prompt = builder.build_system_prompt(include_memory=False)
    assert "Sandbox Folder Rules" in prompt
    assert "`repository_catalog`" in prompt
    assert str(documents) not in prompt
    assert "Only navigation metadata" not in prompt
    assert "OMIT_THIS_MAP_DESCRIPTION" not in prompt
    assert "CONTENTS_MUST_NOT_BE_PRELOADED" not in prompt
    policy.validate_path(documents / "unmapped/new.txt", "write")


def test_sandbox_write_boundary_holds_before_any_folder_is_saved(tmp_path):
    home, outside = tmp_path / "home", tmp_path / "outside"
    home.mkdir()
    outside.mkdir()
    store = FolderGrantStore(
        agent_home=home,
        instance_root=tmp_path / "instance",
        path=tmp_path / "instance/webui/folder-grants.json",
    )
    assert not store.view.is_managed
    policy = ResourceAccessPolicy(workspace=home, folder_grants=store.view, sandbox_default=True)
    assert policy.managed_mode
    policy.validate_path(outside / "readme", "read")
    policy.validate_path(home / "notes.txt", "write")
    with pytest.raises(PermissionError):
        policy.validate_path(outside / "notes.txt", "write")


def test_cli_channel_policy_keeps_legacy_access_until_grants_activate(tmp_path):
    home, outside = tmp_path / "home", tmp_path / "outside"
    home.mkdir()
    outside.mkdir()
    store = FolderGrantStore(
        agent_home=home,
        instance_root=tmp_path / "instance",
        path=tmp_path / "instance/webui/folder-grants.json",
    )
    policy = ResourceAccessPolicy(workspace=home, folder_grants=store.view)
    assert not policy.managed_mode
    policy.validate_path(outside / "notes.txt", "write")


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="requires Linux /proc process environment paths",
)
def test_sandbox_file_reads_cannot_reach_gateway_process_environment(tmp_path):
    import os
    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    project.mkdir()
    store = FolderGrantStore(agent_home=home, instance_root=tmp_path / "instance", path=tmp_path / "instance/webui/folder-grants.json")
    store.upsert({"path": str(project), "file_access": "read_write", "commands": False}, expected_revision=0)
    policy = ResourceAccessPolicy(workspace=home, folder_grants=store.view)
    for path in (Path('/proc/self/environ'), Path(f'/proc/{os.getpid()}/environ'), Path(f'/proc/{os.getpid()}/task')):
        with pytest.raises(PermissionError, match="Host process state"):
            policy.validate_path(path, "read")
    policy.validate_path(Path('/proc/cpuinfo'), "read")


@pytest.mark.asyncio
async def test_sandbox_generated_media_read_only_opt_in(tmp_path: Path, monkeypatch):
    import shlex
    from hashlib import sha256

    from kohaku.agent.tools.context import RequestContext, request_context
    from kohaku.agent.tools.filesystem import ReadFileTool
    from kohaku.agent.tools.sandbox import managed_bwrap_available
    from kohaku.agent.tools.shell import ExecTool, ExecToolConfig

    if not managed_bwrap_available():
        pytest.skip("Requires working bubblewrap")

    instance = tmp_path / "instance"
    home = instance / "workspace"
    media = instance / "media"
    generated = media / "generated"
    image = generated / "2026-10-01" / "retained.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"retained image fixture")
    digest = sha256(image.read_bytes()).hexdigest()
    home.mkdir()

    protected = {
        instance / "config.json": b"fixture config marker",
        instance / "sessions" / "chat.jsonl": b"fixture session marker",
        media / "attachments" / "file.png": b"fixture attachment marker",
    }
    for path, data in protected.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", instance / "config.json")

    store = FolderGrantStore(agent_home=home, instance_root=instance)
    policy = ResourceAccessPolicy(
        workspace=home, restrict_to_workspace=True, folder_grants=store.view, sandbox_default=True,
    )
    reader = ReadFileTool(
        workspace=home, allowed_dir=home, restrict_to_workspace=True, resource_policy=policy,
    )

    def executor(config: ExecToolConfig) -> ExecTool:
        return ExecTool.from_exec_config(
            config, working_dir=str(home), restrict_to_workspace=True, resource_policy=policy,
            read_file_tool=reader,
        )

    request = RequestContext(
        channel="websocket", chat_id="media-test", session_key="websocket:media-test",
        workspace=home, managed_webui_origin=True, media_root=media,
    )
    quoted_image = shlex.quote(str(image))
    read = f"sha256sum -- {quoted_image}"
    discover = f"find {shlex.quote(str(generated))} -name retained.png -print 2>/dev/null && {read}"

    with request_context(request):
        default = executor(ExecToolConfig())
        hidden = str(await default.execute(command=discover))
        assert str(image) not in hidden and digest not in hidden
        mounted = str(await default.execute(command=read, input_files=[str(image)]))
        assert digest in mounted

        enabled = executor(ExecToolConfig.model_validate({"sandboxReadGeneratedMedia": True}))
        visible = str(await enabled.execute(command=discover))
        assert str(image) in visible and digest in visible
        await enabled.execute(command=f"printf changed > {quoted_image}")
        assert sha256(image.read_bytes()).hexdigest() == digest

        for path, data in protected.items():
            output = str(await enabled.execute(command=f"cat -- {shlex.quote(str(path))} 2>/dev/null"))
            assert data.decode() not in output
            assert path.read_bytes() == data
