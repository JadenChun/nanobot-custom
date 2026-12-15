"""Interrupted worktree claims and owner exits preserve unrelated directories."""

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from kohaku.agent.loop import AgentLoop
from kohaku.agent.tools.exec_session import ExecSessionManager
from kohaku.config.schema import Config
from kohaku.projects import creation as creation_module
from kohaku.projects.creation import ProjectCreation, _Preview
from kohaku.projects.gateway_dispatch import GatewayDispatch
from kohaku.projects.lifecycle import LaunchHeldError
from kohaku.projects.worktree import WorktreeError, _identity, _receipt, create_worktree
from kohaku.session.allocation import SessionAllocator
from tests.projects.test_worktree import git
from tests.webui.test_projects_mutations_http import _setup_http


@pytest.fixture
async def creation(tmp_path: Path) -> AsyncIterator[ProjectCreation]:
    store, sessions, lease, _, invalidator, _, _, _, workspace = await _setup_http(tmp_path)
    processes = ExecSessionManager()
    try:
        git(workspace, "init", "-b", "main")
        (workspace / "file").write_text("base")
        git(workspace, "add", "file")
        git(workspace, "commit", "-m", "initial")
        await store.create_project(project_id="p", name="Draft")
        agent = Mock(spec=AgentLoop)
        agent.sessions = sessions
        agent.run_control = Mock()
        agent.run_control.active_keys.return_value = ()
        agent.run_control.active_run.return_value = None
        agent.pending_approvals_for_key.return_value = ()
        agent.delegated_writer_roots.return_value = frozenset()
        agent.subagents = Mock()
        agent.subagents.get_running_count.return_value = 0
        agent.subagents.get_running_count_by_session.return_value = 0
        yield ProjectCreation(GatewayDispatch(store, agent, Config(), processes, invalidator))
    finally:
        await processes.close_all()
        if lease.close:
            await lease.close()


async def tree_preview(creation: ProjectCreation, *, claim: bool = True) -> tuple[dict[str, Any], _Preview]:
    item = await creation.execute("projects.creation.preview", dict(
        project_id="p", operation_id="tree", kind="worktree",
        workspace=str(creation.sessions.workspace), branch="review",
    ))
    row = await creation._row("p", "tree")
    assert row
    preview = _Preview.model_validate_json(row["preview"])
    if claim:
        await creation.store.run_write(lambda c: creation._claim(c, preview))
    return item, preview


def confirmation(item: dict[str, Any]) -> dict[str, Any]:
    return dict(project_id="p", operation_id="exit", preview_id=item["preview_id"], digest=item["digest"])


@pytest.mark.parametrize("point", ["before_receipt", "git"])
async def test_failure_after_claim_is_failed(
    creation: ProjectCreation, monkeypatch: pytest.MonkeyPatch, point: str,
) -> None:
    item, preview = await tree_preview(creation, claim=False)
    if point == "before_receipt":
        def interrupted(*args: object, **kwargs: Any):
            kwargs["claim_preview"]()
            raise OSError("/private/secret should never be persisted")

        monkeypatch.setattr(creation_module, "create_worktree", interrupted)
        expected = LaunchHeldError
    else:
        from kohaku.projects import worktree
        original = worktree._git

        def fail(root: Path, *args: str) -> str:
            if args[:2] == ("worktree", "add"):
                raise WorktreeError("/private/secret should never be persisted")
            return original(root, *args)

        monkeypatch.setattr(worktree, "_git", fail)
        expected = WorktreeError
    with pytest.raises(expected):
        await creation.execute("projects.creation.confirm", confirmation(item))
    row = await creation._row("p", "tree")
    assert row and row["state"] == "failed" and row["failure_reason"] == "creation_interrupted"
    result = await creation.execute("projects.worktree.discard", confirmation(item))
    assert result["state"] == "discarded"
    assert preview.tree and not preview.tree.destination.exists()
    assert not (await creation.detail("p"))["items"]
    assert (await creation.execute("projects.worktree.discard", confirmation(item)))["state"] == "discarded"
    with pytest.raises(LaunchHeldError):
        await creation.execute("projects.creation.confirm", confirmation(item))


@pytest.mark.parametrize("state", ["pending", "failed"])
async def test_discard_survives_archival_and_stale_revision(
    creation: ProjectCreation, state: str,
) -> None:
    item, preview = await tree_preview(creation)
    assert preview.tree
    preview.tree.destination.mkdir()
    _receipt(preview.tree).write_text(_identity(preview.tree.destination), encoding="ascii")
    if state == "failed":
        await creation.store.run_write(lambda c: c.execute(
            "UPDATE creation_previews SET state='failed'"
        ).rowcount)
    await creation.store.update_project("p", expected_revision=1, archived=True)
    assert (await creation.detail("p"))["items"][0]["state"] == state
    assert (await creation.execute("projects.worktree.discard", confirmation(item)))["state"] == "discarded"
    assert not preview.tree.destination.exists()


@pytest.mark.parametrize("directory", ["nonempty", "symlink", "receipt_mismatch", "replaced"])
async def test_discard_preserves_unverified_directories(
    creation: ProjectCreation, directory: str,
) -> None:
    item, preview = await tree_preview(creation)
    tree = preview.tree
    assert tree
    outside = tree.destination.parent / "unrelated"
    outside.mkdir()
    if directory == "symlink":
        tree.destination.symlink_to(outside, target_is_directory=True)
    else:
        tree.destination.mkdir()
        _receipt(tree).write_text(_identity(tree.destination), encoding="ascii")
        if directory == "nonempty":
            (tree.destination / "keep").write_text("owner data")
        elif directory == "receipt_mismatch":
            _receipt(tree).write_text("invalid", encoding="ascii")
        else:
            # A different directory at the same path cannot be adopted.
            tree.destination.rename(outside / "original")
            tree.destination.mkdir()
    with pytest.raises(WorktreeError):
        await creation.execute("projects.worktree.discard", confirmation(item))
    assert tree.destination.exists()
    row = await creation._row("p", "tree")
    assert row and row["state"] == "pending"
    if directory == "nonempty":
        assert (tree.destination / "keep").read_text() == "owner data"


@pytest.mark.parametrize("branch", ["no_receipt", "empty", "ready", "nonempty"])
async def test_startup_preview_branches(
    creation: ProjectCreation, branch: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, preview = await tree_preview(creation)
    tree = preview.tree
    assert tree
    if branch == "ready":
        create_worktree(tree, actor_id=creation.owner.installation, confirmed_digest=tree.digest, writers=tuple)
    elif branch != "no_receipt":
        tree.destination.mkdir()
        _receipt(tree).write_text(_identity(tree.destination), encoding="ascii")
        if branch == "nonempty":
            (tree.destination / "keep").write_text("owner data")

    def refuse(*_: object, **__: object):
        raise AssertionError("Startup must never create anything")

    monkeypatch.setattr(creation_module, "create_worktree", refuse)
    monkeypatch.setattr(SessionAllocator, "allocate", refuse)
    await creation.startup_sweep()
    row = await creation._row("p", "tree")
    assert row and row["state"] == ("ready" if branch == "ready" else "failed")
    if branch == "empty":
        assert not tree.destination.exists()
    elif branch == "nonempty":
        assert (tree.destination / "keep").read_text() == "owner data"
    elif branch == "ready":
        assert (tree.destination / "file").read_text() == "base"
    else:
        assert row["failure_reason"] == "receipt_missing"


async def test_gateway_startup_sweep_errors_do_not_block(
    creation: ProjectCreation, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail(_: ProjectCreation) -> None:
        raise OSError("store temporarily unavailable")

    monkeypatch.setattr(ProjectCreation, "startup_sweep", fail)
    await creation.runtime.start()
    await creation.runtime.close()


async def test_discard_during_creation_refuses_until_effect_settles(
    creation: ProjectCreation,
) -> None:
    from kohaku.projects.worktree import worktree_guard

    item, preview = await tree_preview(creation)
    assert preview.tree
    with worktree_guard(preview.tree):
        with pytest.raises(WorktreeError, match="in progress"):
            await creation.execute("projects.worktree.discard", confirmation(item))
    await asyncio.sleep(0)
    assert (await creation.execute("projects.worktree.discard", confirmation(item)))["state"] == "discarded"


async def reserved_launch(creation: ProjectCreation) -> dict[str, Any]:
    item = await creation.execute("projects.creation.preview", dict(
        project_id="p", operation_id="launch", kind="session", title="Draft", role="Writer",
        workspace=str(creation.sessions.workspace),
    ))
    row = await creation._row("p", "launch")
    assert row
    preview = _Preview.model_validate_json(row["preview"])
    assert preview.request
    lifecycle = await creation._lifecycle(preview)
    await lifecycle.reserve(creation.owner, preview.request, claim_preview=lambda c: creation._claim(c, preview))
    return item


@pytest.mark.parametrize("action", ["projects.launch.abandon", "projects.worktree.discard"])
async def test_owner_exit_http_and_shared_socket(
    creation: ProjectCreation, tmp_path: Path, action: str,
) -> None:
    import json

    from kohaku.projects import ProjectsMutationService
    from tests.webui.test_projects_mutations_http import _post_req, _ws_connection

    _, _, lease, _, _, _, http, token, _ = await _setup_http(tmp_path / "http")
    try:
        http.projects_mutations = ProjectsMutationService(creation.store, creation=creation)
        item = await reserved_launch(creation) if action.endswith("abandon") else (await tree_preview(creation))[0]
        await creation.store.update_project("p", expected_revision=1, archived=True)
        body = confirmation(item)
        path = "/api/" + action.replace(".", "/")
        invalid = await http.dispatch(None, _post_req(path, token, dict(body, digest="other")))
        assert invalid and invalid.status_code == 409
        response = await http.dispatch(None, _post_req(path, token, body))
        assert response and response.status_code == 200, response.body if response else None
        expected = "abandoned" if action.endswith("abandon") else "discarded"
        field = "allocation" if action.endswith("abandon") else "state"
        assert json.loads(response.body)[field] == expected
        replay = await http.dispatch_webui_mutation(_ws_connection(), action, body)
        assert replay.status_code == 200 and json.loads(replay.body)[field] == expected
        if action.endswith("abandon"):
            assert (await creation.detail("p"))["items"][0]["allocation"] == "abandoned"
    finally:
        if lease.close:
            await lease.close()


async def test_http_launch_held_error_code(creation: ProjectCreation, tmp_path: Path) -> None:
    import json

    from kohaku.projects import ProjectsMutationService
    from tests.webui.test_projects_mutations_http import _ws_connection

    _, _, lease, _, _, _, http, _, _ = await _setup_http(tmp_path / "http")
    try:
        item = await reserved_launch(creation)
        await creation.store.run_write(lambda c: c.execute(
            "UPDATE launch_reservations SET state='unknown'"
        ).rowcount)
        http.projects_mutations = ProjectsMutationService(creation.store, creation=creation)
        response = await http.dispatch_webui_mutation(
            _ws_connection(), "projects.creation.reconcile", confirmation(item),
        )
        assert response.status_code == 409 and json.loads(response.body)["error"] == "launch_held"
    finally:
        if lease.close:
            await lease.close()


@pytest.mark.parametrize("action", ["projects.launch.abandon", "projects.worktree.discard"])
async def test_mobile_owner_exit_paths(
    creation: ProjectCreation, tmp_path: Path, action: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from kohaku.projects import ProjectsMutationService
    from tests.remote.test_mobile_projects_mutations import (
        ORIGIN,
        _envelope_dict,
        _setup_mobile_edge,
    )
    from tests.webui.test_projects_mutations_http import _ws_connection

    item = await reserved_launch(creation) if action.endswith("abandon") else (await tree_preview(creation))[0]
    await creation.store.update_project("p", expected_revision=1, archived=True)
    service = ProjectsMutationService(creation.store, creation=creation)
    _, tokens, _, edge, http = _setup_mobile_edge(
        tmp_path / "mobile", work_store=creation.store, sessions=creation.sessions, mutations=service,
    )
    owner_pair = tokens.issue_device(
        "install-owner", ("chat.read", "chat.write", "owner"),
        device_fingerprint="a" * 64, device_generation=1, origin=ORIGIN,
    )
    writer_pair = tokens.issue_device(
        "install-writer", ("chat.read", "chat.write"),
        device_fingerprint="b" * 64, device_generation=1, origin=ORIGIN,
    )
    owner = await edge.validator.validate(owner_pair.access_token)
    writer = await edge.validator.validate(writer_pair.access_token)
    body = confirmation(item)

    async def revalidate(_: object) -> bool:
        return True

    monkeypatch.setattr(http, "mobile_revalidator", revalidate)
    status, detail = await http.mobile_api_payload(
        "/api/projects/p", owner=True, installation_id=owner.installation_id,
    )
    assert status == 200 and detail["project"]["archived"]
    assert detail["creation"]["items"][0]["state"] == "pending"
    assert not detail["creation"]["roots"]
    denied = await http.dispatch_webui_mutation(_ws_connection(mobile_identity=writer), action, body)
    assert denied.status_code == 403
    # The live Mobile UI sends the same webui_request as Desktop.
    response = await http.dispatch_webui_mutation(_ws_connection(mobile_identity=owner), action, body)
    assert response.status_code == 200, response.body
    field, expected = ("allocation", "abandoned") if action.endswith("abandon") else ("state", "discarded")
    assert json.loads(response.body)[field] == expected
    # The declared edge envelope path also reaches the same idempotent exit.
    envelope = _envelope_dict(
        request_id="req_exit", installation_id=owner.installation_id, principal=owner.installation_id,
        action=action, payload={k: v for k, v in body.items() if k != "operation_id"},
    )
    result = await edge.handle_ws_frame(owner, 1, {"type": "mutation", "envelope": envelope})
    assert result["ok"] and result["response"][field] == expected
    replay = await edge.handle_ws_frame(owner, 1, {"type": "mutation", "envelope": envelope})
    assert replay["ok"] and replay["result"]["decision"] == "replayed"


@pytest.mark.parametrize("receipt", ["missing", "incomplete"])
async def test_discard_empty_directory_after_receipt_write_failure(
    creation: ProjectCreation, receipt: str,
) -> None:
    item, preview = await tree_preview(creation)
    assert preview.tree
    preview.tree.destination.mkdir()
    if receipt == "incomplete":
        _receipt(preview.tree).write_text("", encoding="ascii")
    result = await creation.execute("projects.worktree.discard", confirmation(item))
    assert result["state"] == "discarded" and not preview.tree.destination.exists()


@pytest.mark.parametrize("branch", ["absent", "found", "lookup_error"])
async def test_creation_startup_launch_wiring(
    creation: ProjectCreation, branch: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    await reserved_launch(creation)
    row = await creation._row("p", "launch")
    assert row
    preview = _Preview.model_validate_json(row["preview"])
    assert preview.request
    lifecycle = await creation._lifecycle(preview)
    if branch != "absent":
        lifecycle.allocator.allocate(lifecycle._chat(creation.owner, preview.request, None))
    await creation.store.run_write(lambda c: c.execute(
        "UPDATE launch_reservations SET state='unknown'"
    ).rowcount)

    def refuse(*_: object, **__: object):
        raise AssertionError("Startup never allocates")

    monkeypatch.setattr(SessionAllocator, "allocate", refuse)
    if branch == "lookup_error":
        monkeypatch.setattr(SessionAllocator, "lookup", refuse)
    await creation.startup_sweep()
    prior = await lifecycle.lookup(creation.owner, "launch")
    assert prior
    assert prior[1].state == {"absent": "abandoned", "found": "linked", "lookup_error": "unknown"}[branch]
    assert len(await creation.store.list_assignments()) == (1 if branch == "found" else 0)
    row = await creation._row("p", "launch")
    assert row and row["state"] == ("ready" if branch == "found" else "pending")
