"""Tests for Increment-2 WP-7A Mobile owner projects mutations and parity contracts."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import pytest
from websockets.datastructures import Headers
from websockets.http11 import Request as WsRequest

from kohaku.bus.queue import MessageBus
from kohaku.channels.websocket.runtime import WebSocketConfig
from kohaku.projects import (
    ProjectsInvalidationCoordinator,
    ProjectsReadProjection,
    SourceOrigin,
    WorkEntryPayload,
    WorkStore,
)
from kohaku.projects.creation import ProjectCreation
from kohaku.projects.memory_guard import ProjectMemoryGuard
from kohaku.projects.mutations import ProjectsMutationService
from kohaku.projects.shared_artifacts import SharedArtifactStore
from kohaku.remote.auth import TokenService
from kohaku.remote.edge import EdgeAuthError, MobileGatewayEdge, OwnerAccessValidator
from kohaku.remote.ipc import OwnerIPCServer
from kohaku.remote.operations import load_registry, mobile_frame_allowed, mobile_mutation_allowed
from kohaku.remote.protocol import MutationEnvelope, MutationMode, stable_operation_digest
from kohaku.remote.replay import OperationReplayCache
from kohaku.remote.store import RemoteAccessStore
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.manager import SessionManager
from kohaku.session.runtime_authority import DurableSessionAuthority
from kohaku.session.turn_writer import SourceTurnWriter
from kohaku.webui.gateway_services import build_gateway_services
from tests.projects.test_creation_recovery import confirmation
from tests.projects.test_creation_recovery import creation as creation
from tests.projects.test_worktree_remove_service import ready_tree
from tests.webui.test_projects_mutations_http import _ws_connection

ORIGIN = "https://mobile.tail1234.ts.net"

PROJECT_MUTATION_ACTIONS = (
    "projects.project.create",
    "projects.outcome.create",
    "projects.outcome.update",
    "projects.assignment.attach",
    "projects.assignment.end",
    "projects.assignment.archive",
    "projects.assignment.reconnect",
    "projects.question.resolve",
    "projects.decision.correct",
    "projects.artifact.share",
    "projects.artifact.revoke",
    "projects.project.purge",
)


def _envelope_dict(
    *,
    request_id: str,
    installation_id: str,
    principal: str,
    action: str,
    payload: dict[str, Any],
    epoch: int = 1,
    gateway_generation: int = 1,
    mode: MutationMode = MutationMode.SUBMIT,
) -> dict[str, Any]:
    env = MutationEnvelope(
        request_id=request_id,
        installation_id=installation_id,
        principal=principal,
        action=action,
        digest=stable_operation_digest(principal, action, payload),
        gateway_generation=gateway_generation,
        epoch=epoch,
        mode=mode,
        payload=payload,
    )
    return env.model_dump(mode="json")


def _setup_mobile_edge(
    tmp_path: Path,
    *,
    work_store: WorkStore,
    sessions: SessionManager,
    mutations: ProjectsMutationService | None,
):
    state_dir = tmp_path / "remote-state"
    access_store = RemoteAccessStore(state_dir)
    access_store.load_or_create()
    access_store.set_enabled(True)
    tokens = TokenService(access_store)
    ipc = OwnerIPCServer(access_store, tokens=tokens)

    class LocalIPCClient:
        def validate_access(self, token: str) -> dict[str, Any]:
            res = ipc._dispatch(
                {
                    "method": "validate_access",
                    "role": "gateway",
                    "params": {"access_token": token},
                }
            )
            if not res.get("ok"):
                raise EdgeAuthError(401, str(res.get("error", "invalid_access")))
            return res["result"]

    invalidator = ProjectsInvalidationCoordinator(bus=MessageBus(), work_store=work_store)
    projection = ProjectsReadProjection(
        work_store,
        source_reader=sessions,
        session_metadata_reader=sessions,
        invalidation_coordinator=invalidator,
        mutations_enabled=mutations is not None,
    )
    ws_cfg = WebSocketConfig(host="127.0.0.1", token="desktop-secret")
    services = build_gateway_services(
        config=ws_cfg,
        bus=MessageBus(),
        session_manager=sessions,
        workspace_path=tmp_path / "workspace",
        default_restrict_to_workspace=True,
        config_path=tmp_path / "config.json",
        runtime_model_name=lambda: "claude-sonnet-4-5",
        runtime_surface="browser",
        runtime_capabilities_overrides={},
        projects_projection=projection,
        projects_invalidator=invalidator,
    )
    http = services.http
    http.projects_mutations = mutations

    async def read_handler(_identity: Any, _query: dict[str, list[str]]) -> dict[str, Any]:
        return http.mobile_read_payload()

    replay_cache = OperationReplayCache()
    edge = MobileGatewayEdge(
        OwnerAccessValidator(LocalIPCClient(), cache_ttl=0.0),
        generation_provider=lambda: 1,
        socket_epoch=1,
        read_handler=read_handler,
        replay_cache=replay_cache,
        mutation_handler=http.mobile_projects_mutation,
    )
    return access_store, tokens, services, edge, http


def test_mobile_registry_registers_all_10_projects_mutations_as_owner_submit() -> None:
    registry = load_registry()
    for action in PROJECT_MUTATION_ACTIONS:
        spec = registry.mutations.get(action)
        assert spec is not None, action
        assert spec.enabled is True
        assert spec.kind == "mutation"
        assert spec.scope == "owner"
        assert spec.replay == "submit"
        assert mobile_mutation_allowed(("owner", "chat.write"), action)
        assert mobile_frame_allowed(
            ("owner", "chat.write"), {"type": "webui_request", "action": action}
        )
        assert not mobile_mutation_allowed(("chat.read", "chat.write"), action)
        assert not mobile_frame_allowed(
            ("chat.read", "chat.write"), {"type": "webui_request", "action": action}
        )


async def test_mobile_mutation_envelope_propagation_replay_non_owner_revocation_and_503(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    lease = await DurableSessionAuthority(
        workspace, sessions_root=tmp_path / "sessions"
    ).acquire()
    sessions = lease.manager
    owner_store_id = hashlib.sha256(str(sessions.sessions_dir.resolve()).encode()).hexdigest()
    work_store = WorkStore(tmp_path / "work" / "projects.db", owner_store_id=owner_store_id)
    await work_store.initialize()

    mutations = ProjectsMutationService(
        work_store,
        shared_artifacts=SharedArtifactStore(work_store),
        memory_guard=ProjectMemoryGuard(work_store, store_identity=owner_store_id),
        source_reader=sessions,
        default_workspace=workspace,
    )
    access_store, tokens, _services, edge, http = _setup_mobile_edge(
        tmp_path, work_store=work_store, sessions=sessions, mutations=mutations
    )
    try:
        owner_pair = tokens.issue_device(
            "install-owner-m",
            ("chat.read", "chat.write", "owner"),
            device_fingerprint="a" * 64,
            device_generation=1,
            origin=ORIGIN,
        )
        chat_writer_pair = tokens.issue_device(
            "install-chat-m",
            ("chat.read", "chat.write"),
            device_fingerprint="b" * 64,
            device_generation=1,
            origin=ORIGIN,
        )
        owner_id = await edge.validator.validate(owner_pair.access_token)
        chat_id = await edge.validator.validate(chat_writer_pair.access_token)
        assert owner_id.is_owner is True
        assert chat_id.is_owner is False

        # Non-owner refused on edge handle_ws_frame
        denied_frame = await edge.handle_ws_frame(
            chat_id,
            1,
            {
                "type": "mutation",
                "envelope": _envelope_dict(
                    request_id="req_non_owner_1",
                    installation_id="install-chat-m",
                    principal=chat_id.installation_id,
                    action="projects.project.create",
                    payload={"name": "Unauthorized"},
                ),
            },
        )
        assert denied_frame["ok"] is False
        assert denied_frame["error"] == "owner_required"

        # Mismatched body operation_id vs envelope.request_id rejected before applying effect
        mismatch_frame = await edge.handle_ws_frame(
            owner_id,
            1,
            {
                "type": "mutation",
                "envelope": _envelope_dict(
                    request_id="req_env_1",
                    installation_id="install-owner-m",
                    principal=owner_id.installation_id,
                    action="projects.project.create",
                    payload={"operation_id": "req_other", "name": "Mismatch"},
                ),
            },
        )
        assert mismatch_frame["ok"] is False
        assert mismatch_frame["error"] == "operation_id_mismatch"

        # Valid owner mutation propagates envelope.request_id -> operation_id cleanly
        create_frame = await edge.handle_ws_frame(
            owner_id,
            1,
            {
                "type": "mutation",
                "envelope": _envelope_dict(
                    request_id="req_proj_create_1",
                    installation_id="install-owner-m",
                    principal=owner_id.installation_id,
                    action="projects.project.create",
                    payload={"name": "Mobile Project", "workspace_refs": [str(workspace)]},
                ),
            },
        )
        assert create_frame["ok"] is True
        assert create_frame["result"]["decision"] == "applied"
        assert create_frame["response"]["operation_id"] == "req_proj_create_1"
        assert create_frame["response"]["replayed"] is False
        project_id = create_frame["response"]["project"]["id"]

        # Exact replay returns decision="replayed" with 0 duplicate effects
        replay_frame = await edge.handle_ws_frame(
            owner_id,
            1,
            {
                "type": "mutation",
                "envelope": _envelope_dict(
                    request_id="req_proj_create_1",
                    installation_id="install-owner-m",
                    principal=owner_id.installation_id,
                    action="projects.project.create",
                    payload={"name": "Mobile Project", "workspace_refs": [str(workspace)]},
                ),
            },
        )
        assert replay_frame["ok"] is True
        assert replay_frame["result"]["decision"] == "replayed"
        assert len(await work_store.list_projects()) == 1

        # Question resolution direct_input_conflict surfaces 409 via Mobile edge cleanly
        worker_key = "websocket:mob-worker"
        sessions.upsert_session_metadata(
            worker_key, {"webui": True, "title": "Mob Worker"}, create_if_absent=True
        )
        backend = sessions._jsonl_store  # pyright: ignore[reportPrivateUsage]
        async with acquire_execution(backend, worker_key, run_id="r1") as owner_exec:
            writer = SourceTurnWriter(backend.source, owner_exec, run_id="r1")
            writer.begin_root_turn(turn_id="t1")
            writer.append_message({"role": "user", "content": "Start"})
            writer.append_message({"role": "assistant", "content": "Asking question"})
            writer.settle_root_turn("completed", turn_id="t1")
        s1 = sessions.read_saved_source_metadata(worker_key)
        assert s1 is not None
        origin = SourceOrigin(
            store_identity=owner_store_id,
            session_key=worker_key,
            incarnation=s1.state.incarnation,
            generation=s1.state.generation,
        )
        asg = await work_store.link_session(origin=origin, project_id=project_id, role="Research")
        q_entry = await work_store.append_work_entry(
            project_id=project_id,
            assignment_id=asg.id,
            kind="question",
            actor_kind="worker",
            actor_id=worker_key,
            subject="scope",
            payload=WorkEntryPayload(
                summary="Approve scope?",
                source_origin=origin,
                source_revision=int(s1.state.revision),
                question_status="open",
            ),
        )
        # Intervening direct user input in canonical transcript
        tid2 = f"t2-{uuid.uuid4().hex[:6]}"
        async with acquire_execution(backend, worker_key, run_id="r2") as owner_exec2:
            writer2 = SourceTurnWriter(backend.source, owner_exec2, run_id="r2")
            writer2.begin_root_turn(turn_id=tid2)
            writer2.append_message({"role": "user", "content": "Wait — include support costs too"})
            writer2.append_message({"role": "assistant", "content": "Added"})
            writer2.settle_root_turn("completed", turn_id=tid2)

        conflict_frame = await edge.handle_ws_frame(
            owner_id,
            1,
            {
                "type": "mutation",
                "envelope": _envelope_dict(
                    request_id="req_q_conflict",
                    installation_id="install-owner-m",
                    principal=owner_id.installation_id,
                    action="projects.question.resolve",
                    payload={
                        "project_id": project_id,
                        "question_entry_id": q_entry.id,
                        "expected_revision": q_entry.revision,
                        "answer_value": "Yes",
                    },
                ),
            },
        )
        assert conflict_frame["ok"] is False
        assert conflict_frame["error"] == "direct_input_conflict"
        assert conflict_frame["status_code"] == 409

        # dispatch_webui_mutation checks mobile_revalidator and rejects after revocation
        http.mobile_revalidator = lambda _conn: _async_bool(True)
        mobile_ws_conn = SimpleNamespace(
            request=SimpleNamespace(headers=Headers({"Host": "127.0.0.1:8765"})),
            mobile_identity=owner_id,
        )
        ws_out = await http.dispatch_webui_mutation(
            mobile_ws_conn,
            "projects.outcome.create",
            {
                "operation_id": "req_ws_out_1",
                "project_id": project_id,
                "objective": "Mobile WS Outcome",
            },
        )
        assert ws_out.status_code == 200
        assert json.loads(bytes(ws_out.body))["outcome"]["objective"] == "Mobile WS Outcome"

        # Revoke owner device and invalidate validator
        access_store.revoke_device("install-owner-m")
        await edge.validator.invalidate("install-owner-m")
        http.mobile_revalidator = lambda _conn: _async_bool(False)
        revoked_ws = await http.dispatch_webui_mutation(
            mobile_ws_conn,
            "projects.outcome.create",
            {
                "operation_id": "req_ws_out_2",
                "project_id": project_id,
                "objective": "Should Fail",
            },
        )
        assert revoked_ws.status_code == 403

        # 503 degradation when projects_mutations is None while mobile reads continue working
        http.projects_mutations = None
        http.projects_unavailable_detail = "store offline"
        new_owner_pair = tokens.issue_device(
            "install-owner-m2",
            ("chat.read", "chat.write", "owner"),
            device_fingerprint="d" * 64,
            device_generation=1,
            origin=ORIGIN,
        )
        new_owner_id = await edge.validator.validate(new_owner_pair.access_token)
        degraded = await edge.handle_ws_frame(
            new_owner_id,
            1,
            {
                "type": "mutation",
                "envelope": _envelope_dict(
                    request_id="req_503_m",
                    installation_id="install-owner-m2",
                    principal=new_owner_id.installation_id,
                    action="projects.project.create",
                    payload={"name": "Offline"},
                ),
            },
        )
        assert degraded["ok"] is False
        assert degraded["error"] == "projects_unavailable"
        assert degraded["status_code"] == 503

        # Mobile read endpoint remains intact during 503 project unavailability
        read_resp = await edge.handle(
            None,
            WsRequest(
                "/mobile/v1/read",
                Headers(
                    {
                        "Host": "mobile.tail1234.ts.net",
                        "Origin": ORIGIN,
                        "Authorization": f"Bearer {new_owner_pair.access_token}",
                    }
                ),
            ),
        )
        assert read_resp is not None and read_resp.status_code == 200
    finally:
        if getattr(lease, "close", None) is not None:
            await getattr(lease, "close")()


async def _async_bool(val: bool) -> bool:
    return val


async def test_mobile_project_purge_owner_contract_replay(tmp_path: Path) -> None:
    from tests.webui.test_projects_mutations_http import _setup_http

    store, sessions, lease, _, invalidator, _, _, _, _ = await _setup_http(tmp_path)
    try:
        await store.create_project(name="Mobile purge", project_id="p")
        mutations = ProjectsMutationService(store)
        _, tokens, _, edge, _ = _setup_mobile_edge(
            tmp_path, work_store=store, sessions=sessions, mutations=mutations,
        )
        async def unexpected_read(_identity: object, _path: str) -> tuple[int, dict[str, Any]]:
            raise AssertionError("Desktop export must not reach a Mobile read handler")

        edge.api_handler = unexpected_read
        payload = {"project_id": "p", "confirm_name": "Mobile purge"}
        for owner in (False, True):
            pair = tokens.issue_device(
                "mobile-owner" if owner else "mobile-writer",
                ("chat.read", "chat.write", "owner") if owner else ("chat.read", "chat.write"),
                device_fingerprint=("a" if owner else "b") * 64,
                device_generation=1, origin=ORIGIN,
            )
            identity = await edge.validator.validate(pair.access_token)
            for suffix in ("", "?project_id=p"):
                download = await edge.handle(None, WsRequest(
                    "/mobile/v1/api?path=" + quote("/api/projects/export" + suffix, safe=""),
                    Headers({"Authorization": f"Bearer {pair.access_token}", "Origin": ORIGIN,
                             "Host": "mobile.tail1234.ts.net"}),
                ))
                assert download is not None and download.status_code == 400
                assert json.loads(bytes(download.body))["error"] == "path_not_allowed"
            envelope = _envelope_dict(
                request_id="mobile-purge", installation_id=identity.installation_id,
                principal=identity.installation_id, action="projects.project.purge", payload=payload,
            )
            envelope["id"] = envelope.pop("request_id")
            frame = {"type": "mutation", "envelope": envelope}
            result = await edge.handle_ws_frame(identity, 1, frame)
            if not owner:
                assert result["error"] == "owner_required"
                assert await store.get_project("p") is not None
                continue
            assert result["ok"] and result["response"]["purged"]
            assert (await edge.handle_ws_frame(identity, 1, frame))["result"]["decision"] == "replayed"
            assert await store.get_project("p") is None
        # Downloads use the existing Desktop-only inventory convention, not a Mobile operation.
        inventory = json.loads((Path(__file__).resolve().parents[2] / "mobile/contracts/desktop-parity.json").read_text())
        export_row = next(row for category in inventory["categories"] for row in category["rows"]
                          if row["id"] == "chat.projects.project.export")
        assert export_row["native"] is None and export_row["auth"]["local_only"]
        assert export_row["exception"]
        assert load_registry().by_id("projects.project.export") is None
    finally:
        invalidator.close()
        await lease.close()


async def test_mobile_remove_worktree_owner_identity_and_replay(
    creation: ProjectCreation, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = await ready_tree(creation)
    mutations = ProjectsMutationService(creation.store, creation=creation)
    _, tokens, _, edge, http = _setup_mobile_edge(
        tmp_path / "mobile", work_store=creation.store, sessions=creation.sessions, mutations=mutations,
    )
    owner_pair = tokens.issue_device(
        "install-owner", ("chat.read", "chat.write", "owner"),
        device_fingerprint="a" * 64, device_generation=1, origin=ORIGIN,
    )
    guest_pair = tokens.issue_device(
        "install-guest", ("chat.read", "chat.write"),
        device_fingerprint="b" * 64, device_generation=1, origin=ORIGIN,
    )
    owner = await edge.validator.validate(owner_pair.access_token)
    guest = await edge.validator.validate(guest_pair.access_token)
    async def revalidate(_: object) -> bool:
        return True

    monkeypatch.setattr(http, "mobile_revalidator", revalidate)
    body = confirmation(item)
    action = "projects.worktree.remove"
    denied = await http.dispatch_webui_mutation(_ws_connection(mobile_identity=guest), action, body)
    assert denied.status_code == 403
    assert Path(item["destination"]).is_dir()
    response = await http.dispatch_webui_mutation(_ws_connection(mobile_identity=owner), action, body)
    assert response.status_code == 200 and json.loads(response.body)["worktree"] == "removed"
    replay = await http.dispatch_webui_mutation(_ws_connection(mobile_identity=owner), action, body)
    assert replay.status_code == 200 and json.loads(replay.body) == json.loads(response.body)
    envelope = _envelope_dict(
        request_id="remove-envelope", installation_id=owner.installation_id,
        principal=owner.installation_id, action=action,
        payload={key: value for key, value in body.items() if key != "operation_id"},
    )
    result = await edge.handle_ws_frame(owner, 1, {"type": "mutation", "envelope": envelope})
    assert result["ok"] and result["response"]["worktree"] == "already_removed"
    again = await edge.handle_ws_frame(owner, 1, {"type": "mutation", "envelope": envelope})
    assert again["ok"] and again["result"]["decision"] == "replayed"
