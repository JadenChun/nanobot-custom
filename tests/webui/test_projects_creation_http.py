"""Exit 5 across the Desktop gateway, paired edge, Git and managed sessions."""

import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import Mock

from kohaku.agent.loop import AgentLoop
from kohaku.agent.tools.exec_session import ExecSessionManager
from kohaku.config.schema import Config, ModelPresetConfig
from kohaku.projects import ProjectsMutationService
from kohaku.projects.creation import ProjectCreation
from kohaku.projects.gateway_dispatch import GatewayDispatch
from tests.projects.test_worktree import git
from tests.remote.test_mobile_projects_mutations import ORIGIN, _envelope_dict, _setup_mobile_edge
from tests.webui.test_projects_mutations_http import _post_req, _setup_http, _ws_connection


async def test_creation(tmp_path: Path) -> None:
    store, sessions, lease, _, invalidator, _, http, token, workspace = await _setup_http(tmp_path)
    processes = ExecSessionManager()
    try:
        root = workspace.resolve()
        git(root, "init", "-b", "main")
        (root / "file").write_text("base")
        git(root, "add", "file")
        git(root, "commit", "-m", "initial")
        (root / "file").write_text("uncommitted")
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
        config = Config(
            model_presets={"deep": ModelPresetConfig(model="openai/gpt-4.1", provider="openai")}
        )
        runtime = GatewayDispatch(store, agent, config, processes, invalidator)
        service = ProjectsMutationService(store, creation=ProjectCreation(runtime))
        http.projects_mutations = service

        async def post(action: str, op: str, status: int = 200, **kw: Any) -> dict[str, Any]:
            result = await http.dispatch(
                None,
                _post_req(
                    "/api/projects/creation/" + action,
                    token,
                    dict(project_id="p", operation_id=op, **kw),
                ),
            )
            assert result and result.status_code == status, result.body if result else None
            return json.loads(result.body)

        def confirmation(view: dict[str, Any]) -> dict[str, Any]:
            return dict(preview_id=view["preview_id"], digest=view["digest"])

        await post("preview", "outside", 409, kind="session", workspace=str(root.parent))
        tree = await post("preview", "tree", kind="worktree", workspace=str(root), branch="review")
        dest = Path(tree["destination"])
        assert not dest.exists()
        await post("confirm", "bad", 409, preview_id="tree", digest="other")
        assert not dest.exists()
        agent.delegated_writer_roots.return_value = frozenset({"websocket:helper"})
        await post("confirm", "blocked", 400, **confirmation(tree))
        assert service.creation and not (await service.creation.detail("p"))["items"]
        assert not dest.exists()
        agent.delegated_writer_roots.return_value = frozenset()
        result = await post("confirm", "create", **confirmation(tree))
        assert result["state"] == "ready" and (dest / "file").read_text() == "base"
        assert not await store.list_assignments(active_only=True)
        assert (root / "file").read_text() == "uncommitted"
        await store.run_write(
            lambda c: (
                c.execute("UPDATE creation_previews SET state='pending' WHERE id='tree'").rowcount
            )
        )
        service.creation = ProjectCreation(runtime)
        await post("confirm", "retry", 409, **confirmation(tree))
        await post("reconcile", "recover", **confirmation(tree))
        args = dict(
            kind="session", title="Read draft", role="Reader", preset="deep", workspace=str(dest)
        )
        await post("preview", "unverified", 409, **args)
        launch = await post("preview", "launch", checkout_id="tree", **args)
        _, tokens, _, edge, _ = _setup_mobile_edge(
            tmp_path, work_store=store, sessions=sessions, mutations=service
        )

        async def mobile(owner: bool):
            pair = tokens.issue_device(
                "install-owner-m" if owner else "install-writer-m",
                ("chat.read", "chat.write", "owner") if owner else ("chat.read", "chat.write"),
                device_fingerprint=("a" if owner else "b") * 64,
                device_generation=1,
                origin=ORIGIN,
            )
            actor = await edge.validator.validate(pair.access_token)
            envelope = _envelope_dict(
                request_id="req_launch",
                installation_id=actor.installation_id,
                principal=actor.installation_id,
                action="projects.creation.confirm",
                payload=dict(project_id="p", **confirmation(launch)),
            )
            return await edge.handle_ws_frame(actor, 1, {"type": "mutation", "envelope": envelope})

        assert (await mobile(False))["error"] == "owner_required"
        response = await mobile(True)
        assert response["ok"], response
        await post("confirm", "repeat", **confirmation(launch))
        (old,) = await store.list_assignments(active_only=True)
        source = sessions.read_existing_canonical_source(old.origin.session_key)
        assert source and not source[1].events
        scope = source[1].header["metadata"]["workspace_scope"]
        assert scope["access_mode"] == "restricted" and scope["project_path"] == str(dest)
        args.update(
            workspace=str(root),
            title="New reader",
            predecessor=dict(
                origin=old.origin.model_dump(), assignment_id=old.id, revision=old.revision
            ),
        )
        replace = await post("preview", "replace", **args)
        await processes.start(
            command="sleep 30",
            cwd=str(dest),
            env=dict(os.environ),
            timeout=40,
            shell_program=None,
            login=False,
            yield_time_ms=5,
            max_output_chars=1024,
            owner_session_key=old.origin.session_key,
        )
        assert not await processes.list()
        assert (old.origin.session_key, str(dest)) in await processes.active_writer_roots()
        await post("confirm", "busy", 409, **confirmation(replace))
        status, legacy = await http.mobile_api_payload("/api/projects/p")
        assert status == 200 and "creation" not in legacy
        status, owner_view = await http.mobile_api_payload(
            "/api/projects/p", owner=True, installation_id="install-owner-m"
        )
        assert status == 200
        assert any(x["state"] == "pending" for x in owner_view["creation"]["items"])
        await processes.terminate_by_owner(old.origin.session_key)
        reply = await http.dispatch_webui_mutation(
            _ws_connection(),
            "projects.creation.reconcile",
            dict(project_id="p", operation_id="finish", **confirmation(replace)),
        )
        assert reply.status_code == 200, reply.body
        (current,) = await store.list_assignments(active_only=True)
        assert current.id != old.id and sessions.read_existing_canonical_source(
            old.origin.session_key
        )
        # One click: the owner names no role, chat, folder or model.
        for number in (1, 2):
            quick = await post("preview", f"quick{number}", kind="session", workspace="")
            assert (quick["role"], quick["title"]) == (f"Session {number}", "")
            assert quick["workspace"] == str(root)
            started = await post("confirm", f"start{number}", **confirmation(quick))
            assert started["allocation"] == "linked"
            opened = sessions.read_existing_canonical_source(started["session_key"])
            assert opened and "title" not in opened[1].header["metadata"]
        assert {a.role for a in await store.list_assignments(active_only=True)} == {
            "Reader", "Session 1", "Session 2",
        }
        agent.execute_turn.assert_not_called()
    finally:
        await processes.close_all()
        if lease.close:
            await lease.close()
