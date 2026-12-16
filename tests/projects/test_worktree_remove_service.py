"""Assignment linkage, durable replay and HTTP errors for created worktrees."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from kohaku.projects import ProjectsMutationService
from kohaku.projects import creation as creation_module
from kohaku.projects.creation import ProjectCreation, _Preview
from kohaku.projects.lifecycle import LaunchHeldError
from kohaku.projects.receipts import OperationPayloadConflictError
from kohaku.projects.worktree import WorktreeInUseError
from tests.projects.test_creation_recovery import confirmation, tree_preview
from tests.projects.test_creation_recovery import creation as creation
from tests.projects.test_worktree import git
from tests.webui.test_projects_mutations_http import _post_req, _setup_http, _ws_connection


async def ready_tree(creation: ProjectCreation) -> dict[str, Any]:
    item, _ = await tree_preview(creation, claim=False)
    return await creation.execute("projects.creation.confirm", confirmation(item))


async def launch_worker(creation: ProjectCreation, tree: dict[str, Any]) -> dict[str, Any]:
    item = await creation.execute("projects.creation.preview", dict(
        project_id="p", operation_id="worker", kind="session", checkout_id=tree["preview_id"],
        workspace=tree["destination"], role="worker", title="Work",
    ))
    return await creation.execute("projects.creation.confirm", dict(confirmation(item), operation_id="launch"))


async def end_worker(creation: ProjectCreation) -> None:
    await creation.store.run_write(lambda c: c.execute(
        "UPDATE assignments SET active=0,ended_at='2026-12-16T00:00:00+00:00'",
    ).rowcount)


async def test_active_assignment_blocks_then_ended_assignment_removes(creation: ProjectCreation) -> None:
    item = await ready_tree(creation)
    await launch_worker(creation, item)
    detail = await creation.detail("p")
    assert detail["items"][0]["worktree_present"]
    assert not detail["items"][0]["worktree_removable"]
    with pytest.raises(WorktreeInUseError):
        await creation.execute("projects.worktree.remove", confirmation(item))
    await end_worker(creation)
    (Path(item["destination"]) / "file").write_text("completed")
    git(Path(item["destination"]), "commit", "-am", "worker complete")
    # Ready trees remain available for cleanup after the project revision changes.
    await creation.store.update_project("p", expected_revision=1, archived=True)
    detail = await creation.detail("p")
    assert detail["items"][0]["worktree_removable"]
    assert detail["items"][0]["worktree_path"] == item["destination"]
    assert detail["items"][0]["worktree_branch"] == item["branch"]
    result = await creation.execute("projects.worktree.remove", confirmation(item))
    assert result["worktree"] == "removed" and result["state"] == "ready"
    assert not Path(item["destination"]).exists()
    detail = await creation.detail("p")
    assert not detail["items"][0]["worktree_present"]
    assert not detail["items"][0]["worktree_removable"]


async def test_removal_receipt_replays_without_git(creation: ProjectCreation, monkeypatch: pytest.MonkeyPatch) -> None:
    item = await ready_tree(creation)
    result = await creation.execute("projects.worktree.remove", confirmation(item))
    remove = Mock(side_effect=AssertionError("replay ran git"))
    monkeypatch.setattr(creation_module, "remove_worktree", remove)
    assert await creation.execute("projects.worktree.remove", confirmation(item)) == result
    remove.assert_not_called()
    with pytest.raises(OperationPayloadConflictError):
        await creation.execute("projects.worktree.remove", dict(confirmation(item), digest="wrong"))


async def test_receipt_operation_id_cannot_be_reused_for_another_preview(creation: ProjectCreation) -> None:
    first = await ready_tree(creation)
    await creation.execute("projects.worktree.remove", confirmation(first))
    second = await creation.execute("projects.creation.preview", dict(
        project_id="p", operation_id="second", kind="worktree",
        workspace=str(creation.sessions.workspace), branch="second",
    ))
    await creation.execute("projects.creation.confirm", confirmation(second))
    with pytest.raises(OperationPayloadConflictError):
        await creation.execute("projects.worktree.remove", confirmation(second))
    assert Path(second["destination"]).is_dir()


async def test_pending_launch_is_ambiguous_and_blocks(creation: ProjectCreation) -> None:
    item = await ready_tree(creation)
    launch = await creation.execute("projects.creation.preview", dict(
        project_id="p", operation_id="worker", kind="session", checkout_id=item["preview_id"],
        workspace=item["destination"], role="worker", title="Work",
    ))
    row = await creation._row("p", launch["preview_id"])
    assert row
    p = _Preview.model_validate_json(row["preview"])
    assert p.request
    lifecycle = await creation._lifecycle(p)
    await lifecycle.reserve(creation.owner, p.request, claim_preview=lambda c: creation._claim(c, p))
    with pytest.raises(WorktreeInUseError):
        await creation.execute("projects.worktree.remove", confirmation(item))
    assert not (await creation.detail("p"))["items"][-1]["worktree_removable"]


async def test_active_assignment_bound_to_reserved_session_blocks(creation: ProjectCreation) -> None:
    item = await ready_tree(creation)
    await launch_worker(creation, item)
    await end_worker(creation)
    await creation.store.run_write(lambda c: c.execute(
        """INSERT INTO assignments
        (id,project_id,role,store_identity,session_key,incarnation,generation,started_source_revision,started_at)
        SELECT 'another',project_id,'another',store_identity,session_key,'new-incarnation',generation,
        started_source_revision,started_at FROM assignments LIMIT 1""",
    ).rowcount)
    with pytest.raises(WorktreeInUseError):
        await creation.execute("projects.worktree.remove", confirmation(item))


async def test_nonready_tree_cannot_be_removed(creation: ProjectCreation) -> None:
    item, _ = await tree_preview(creation, claim=False)
    with pytest.raises(LaunchHeldError):
        await creation.execute("projects.worktree.remove", confirmation(item))


async def test_http_removal_errors_and_replay(creation: ProjectCreation, tmp_path: Path) -> None:
    _, _, lease, _, _, _, http, token, _ = await _setup_http(tmp_path / "http")
    http.projects_mutations = ProjectsMutationService(creation.store, creation=creation)
    try:
        item = await ready_tree(creation)
        await launch_worker(creation, item)
        body = confirmation(item)
        active = await http.dispatch_webui_mutation(_ws_connection(), "projects.worktree.remove", body)
        assert active.status_code == 409 and json.loads(active.body)["error"] == "worktree_in_use"
        await end_worker(creation)
        path = Path(item["destination"]) / "untracked"
        path.write_text("preserve")
        dirty = await http.dispatch(None, _post_req("/api/projects/worktree/remove", token, body))
        assert dirty and dirty.status_code == 409
        assert json.loads(dirty.body)["error"] == "worktree_dirty"
        assert json.loads(dirty.body)["details"] == dict(path=item["destination"], files=["untracked"], total=1)
        path.unlink()
        git(creation.sessions.workspace, "worktree", "lock", item["destination"])
        unverified = await http.dispatch_webui_mutation(_ws_connection(), "projects.worktree.remove", body)
        assert unverified.status_code == 409 and json.loads(unverified.body)["error"] == "worktree_unverified"
        git(creation.sessions.workspace, "worktree", "unlock", item["destination"])
        removed = await http.dispatch_webui_mutation(_ws_connection(), "projects.worktree.remove", body)
        assert removed.status_code == 200 and json.loads(removed.body)["worktree"] == "removed"
        replay = await http.dispatch_webui_mutation(_ws_connection(), "projects.worktree.remove", body)
        assert replay.status_code == 200 and json.loads(replay.body) == json.loads(removed.body)
        status, forbidden = await http._execute_projects_mutation_action(
            "projects.worktree.remove", body, actor_id="guest", owner_authorized=False,
        )
        assert status == 403 and forbidden["error"] == "forbidden"
    finally:
        if lease.close:
            await lease.close()


@pytest.mark.parametrize("broken_link", ["draft", "session", "workspace", "branch"])
async def test_ambiguous_launch_link_refuses_even_after_worker_ends(
    creation: ProjectCreation, broken_link: str,
) -> None:
    item = await ready_tree(creation)
    await launch_worker(creation, item)
    await end_worker(creation)
    if broken_link == "draft":
        await creation.store.run_write(lambda c: c.execute(
            "DELETE FROM creation_previews WHERE id='worker'",
        ).rowcount)
    elif broken_link == "session":
        await creation.store.run_write(lambda c: c.execute(
            "UPDATE launch_reservations SET session_key='websocket:other'",
        ).rowcount)
    else:
        field = "workspace" if broken_link == "workspace" else "worktree_branch"
        await creation.store.run_write(lambda c: c.execute(
            "UPDATE launch_reservations SET confirmed_json=json_set(confirmed_json,?,?)",
            ("$." + field, "other"),
        ).rowcount)
    with pytest.raises(WorktreeInUseError):
        await creation.execute("projects.worktree.remove", confirmation(item))
    assert Path(item["destination"]).is_dir()


async def test_missing_launch_reservation_is_not_assumed_ended(creation: ProjectCreation) -> None:
    item = await ready_tree(creation)
    await launch_worker(creation, item)
    await end_worker(creation)
    await creation.store.run_write(lambda c: c.execute("DELETE FROM launch_reservations").rowcount)
    with pytest.raises(WorktreeInUseError):
        await creation.execute("projects.worktree.remove", confirmation(item))
