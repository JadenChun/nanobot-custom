"""Tests for Increment-2 WP-7A Desktop HTTP POST + WebSocket webui_request project mutations."""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from websockets.datastructures import Headers
from websockets.http11 import Request as WsRequest

from kohaku.agent.tools.context import RequestContext, request_context
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.bus.queue import MessageBus
from kohaku.bus.runtime_events import CommittedUserInput, RuntimeEventContext, UserInputCommitted
from kohaku.channels.websocket.runtime import WebSocketConfig
from kohaku.cli.gateway_runtime import attach_reporting_tool
from kohaku.projects import (
    ProjectsInvalidationCoordinator,
    ProjectsReadProjection,
    SourceOrigin,
    WorkEntryPayload,
    WorkStore,
)
from kohaku.projects.memory_guard import ProjectMemoryGuard
from kohaku.projects.mutations import ProjectsMutationService
from kohaku.projects.reporting_tool import REPORTING_TOOL_NAME
from kohaku.projects.shared_artifacts import SharedArtifactStore
from kohaku.remote.edge import AccessIdentity
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.manager import SessionManager
from kohaku.session.runtime_authority import DurableSessionAuthority
from kohaku.session.turn_writer import SourceTurnWriter
from kohaku.webui.gateway_services import build_gateway_services


@dataclass
class _HttpPostRequest:
    path: str
    headers: Headers
    method: str = "POST"
    body: bytes = b""


def _store_id(sessions_dir: Path) -> str:
    return hashlib.sha256(str(sessions_dir.resolve()).encode()).hexdigest()


async def _commit_turn(
    sessions: SessionManager,
    key: str,
    *,
    title: str | None = None,
    user_text: str = "Task prompt",
    assistant_text: str = "Working",
    turn_id: str | None = None,
    run_id: str | None = None,
) -> tuple[SourceOrigin, int]:
    if title is not None:
        sessions.upsert_session_metadata(
            key, {"webui": True, "title": title}, create_if_absent=True
        )
    tid = turn_id or f"turn-{uuid.uuid4().hex[:8]}"
    rid = run_id or f"run-{tid}"
    backend = sessions._jsonl_store  # pyright: ignore[reportPrivateUsage]
    async with acquire_execution(backend, key, run_id=rid) as owner:
        writer = SourceTurnWriter(backend.source, owner, run_id=rid)
        writer.begin_root_turn(turn_id=tid)
        writer.append_message({"role": "user", "content": user_text})
        writer.append_message({"role": "assistant", "content": assistant_text})
        writer.settle_root_turn("completed", turn_id=tid)
    meta = sessions.read_saved_source_metadata(key)
    assert meta is not None
    origin = SourceOrigin(
        store_identity=_store_id(sessions.sessions_dir),
        session_key=key,
        incarnation=meta.state.incarnation,
        generation=meta.state.generation,
    )
    return origin, int(meta.state.revision)


def _post_req(
    path: str,
    token: str,
    body: dict[str, Any],
    *,
    extra_headers: dict[str, str] | None = None,
) -> _HttpPostRequest:
    headers = Headers(
        {
            "Host": "127.0.0.1:8765",
            "Origin": "http://127.0.0.1:8765",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            **(extra_headers or {}),
        }
    )
    return _HttpPostRequest(
        path=path,
        headers=headers,
        method="POST",
        body=json.dumps(body).encode("utf-8"),
    )


def _ws_connection(
    *,
    mobile_identity: AccessIdentity | None = None,
) -> SimpleNamespace:
    headers = Headers({"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"})
    ns = SimpleNamespace(request=SimpleNamespace(headers=headers))
    if mobile_identity is not None:
        ns.mobile_identity = mobile_identity
    return ns


async def _setup_http(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    lease = await DurableSessionAuthority(
        workspace, sessions_root=tmp_path / "sessions"
    ).acquire()
    sessions = lease.manager
    bus = MessageBus()
    owner_store_id = _store_id(sessions.sessions_dir)
    store = WorkStore(tmp_path / "work" / "projects.db", owner_store_id=owner_store_id)
    await store.initialize()

    invalidator = ProjectsInvalidationCoordinator(bus=bus, work_store=store)
    invalidated_events: list[str] = []
    invalidator.set_emitter(lambda reason, _ids: invalidated_events.append(reason))

    projection = ProjectsReadProjection(
        store,
        source_reader=sessions,
        session_metadata_reader=sessions,
        invalidation_coordinator=invalidator,
        mutations_enabled=True,
    )
    mutations = ProjectsMutationService(
        store,
        shared_artifacts=SharedArtifactStore(store),
        memory_guard=ProjectMemoryGuard(store, store_identity=owner_store_id),
        source_reader=sessions,
        invalidation_coordinator=invalidator,
        default_workspace=workspace,
    )

    cfg = WebSocketConfig(host="127.0.0.1", token="secret-token")
    services = build_gateway_services(
        config=cfg,
        bus=bus,
        session_manager=sessions,
        workspace_path=workspace,
        default_restrict_to_workspace=True,
        config_path=tmp_path / "config.json",
        runtime_model_name=lambda: "claude-sonnet-4-5",
        runtime_surface="browser",
        runtime_capabilities_overrides={},
        projects_projection=projection,
        projects_invalidator=invalidator,
    )
    services.http.projects_mutations = mutations
    api_token = services.tokens.issue_api_token(300)
    return (
        store,
        sessions,
        lease,
        bus,
        invalidator,
        invalidated_events,
        services.http,
        api_token,
        workspace,
    )


async def test_all_10_http_post_and_ws_webui_request_routes_and_error_envelopes(
    tmp_path: Path,
) -> None:
    store, sessions, lease, bus, invalidator, invalidated, http, token, workspace = (
        await _setup_http(tmp_path)
    )
    invalidator.start()
    try:
        conn = _ws_connection()

        # Unauthenticated HTTP POST -> 401
        unauth = await http.dispatch(
            None,
            _post_req("/api/projects/create", "wrong-token", {"operation_id": "op1", "name": "X"}),
        )
        assert unauth is not None and unauth.status_code == 401

        # GET against mutation path -> 405
        get_resp = await http.dispatch(
            None,
            WsRequest("/api/projects/create", Headers({"Authorization": f"Bearer {token}"})),
        )
        assert get_resp is not None and get_resp.status_code == 405

        # X-Operation-Id header propagation succeeds when body omits operation_id
        r_proj = await http.dispatch(
            None,
            _post_req(
                "/api/projects/create",
                token,
                {"name": "Acme Launch", "workspace_refs": [str(workspace)]},
                extra_headers={"X-Operation-Id": "op_hdr_1"},
            ),
        )
        assert r_proj is not None and r_proj.status_code == 200
        assert "no-store" in (r_proj.headers.get("Cache-Control") or "")
        proj_body = json.loads(bytes(r_proj.body))
        assert proj_body["operation_id"] == "op_hdr_1"
        assert proj_body["replayed"] is False
        project_id = proj_body["project"]["id"]

        # X-Operation-Id mismatch vs body operation_id -> 400 invalid_request
        r_mismatch = await http.dispatch(
            None,
            _post_req(
                "/api/projects/create",
                token,
                {"operation_id": "op_body", "name": "Other"},
                extra_headers={"X-Operation-Id": "op_header"},
            ),
        )
        assert r_mismatch is not None and r_mismatch.status_code == 400
        assert json.loads(bytes(r_mismatch.body))["error"] == "invalid_request"

        # GET /api/projects/{id} reports mutations_enabled=True
        detail_resp = await http.dispatch(
            None,
            WsRequest(
                f"/api/projects/{project_id}",
                Headers({"Authorization": f"Bearer {token}"}),
            ),
        )
        assert detail_resp is not None and detail_resp.status_code == 200
        assert json.loads(bytes(detail_resp.body))["mutations_enabled"] is True

        # 2. outcomes.create via WS webui_request
        r_out = await http.dispatch_webui_mutation(
            conn,
            "projects.outcome.create",
            {
                "operation_id": "op_out_1",
                "project_id": project_id,
                "objective": "Ship Q4 deck",
                "criteria": "Final reviewed PDF",
            },
        )
        assert r_out.status_code == 200
        outcome_id = json.loads(bytes(r_out.body))["outcome"]["id"]

        # 3. outcomes.update (hold/unhold) + 409 revision_conflict
        r_upd_bad = await http.dispatch_webui_mutation(
            conn,
            "projects.outcome.update",
            {
                "operation_id": "op_out_badrev",
                "project_id": project_id,
                "outcome_id": outcome_id,
                "expected_revision": 9,
                "held": True,
            },
        )
        assert r_upd_bad.status_code == 409
        assert json.loads(bytes(r_upd_bad.body))["error"] == "revision_conflict"

        r_upd = await http.dispatch_webui_mutation(
            conn,
            "projects.outcome.update",
            {
                "operation_id": "op_out_hold",
                "project_id": project_id,
                "outcome_id": outcome_id,
                "expected_revision": 1,
                "held": False,
                "disposition": "open",
            },
        )
        assert r_upd.status_code == 200

        # 4. assignments.attach + reuse_denied on second project
        origin1, q_rev = await _commit_turn(sessions, "websocket:drafting", title="Drafting")
        r_att = await http.dispatch_webui_mutation(
            conn,
            "projects.assignment.attach",
            {
                "operation_id": "op_att_1",
                "project_id": project_id,
                "outcome_id": outcome_id,
                "role": "Drafting",
                "session_key": "websocket:drafting",
            },
        )
        assert r_att.status_code == 200
        asg_id = json.loads(bytes(r_att.body))["assignment"]["id"]

        p2_resp = await http.dispatch_webui_mutation(
            conn,
            "projects.project.create",
            {"operation_id": "op_p2", "name": "Competing Project"},
        )
        p2_id = json.loads(bytes(p2_resp.body))["project"]["id"]
        r_reuse = await http.dispatch_webui_mutation(
            conn,
            "projects.assignment.attach",
            {
                "operation_id": "op_att_reuse",
                "project_id": p2_id,
                "role": "Drafting",
                "session_key": "websocket:drafting",
            },
        )
        assert r_reuse.status_code == 409
        assert json.loads(bytes(r_reuse.body))["error"] == "reuse_denied"

        # 5. questions.resolve: direct_input_conflict -> resolve -> payload_conflict -> already_resolved
        q_entry = await store.append_work_entry(
            project_id=project_id,
            outcome_id=outcome_id,
            assignment_id=asg_id,
            kind="question",
            actor_kind="worker",
            actor_id="websocket:drafting",
            subject="budget_ceiling",
            payload=WorkEntryPayload(
                summary="Approve RM 25,000 cap?",
                source_origin=origin1,
                source_revision=q_rev,
                question_status="open",
            ),
        )
        _, after_rev = await _commit_turn(
            sessions,
            "websocket:drafting",
            turn_id="turn-race",
            run_id="run-race",
            user_text="Wait until Tuesday",
            assistant_text="Paused",
        )
        await bus.publish(
            UserInputCommitted(
                context=RuntimeEventContext(
                    channel="websocket",
                    chat_id="drafting",
                    session_key="websocket:drafting",
                ),
                input=CommittedUserInput(
                    event_id="evt_race_1",
                    content="Wait until Tuesday",
                    media_paths=(),
                    attachments=(),
                    created_at_ms=500,
                ),
            )
        )

        r_conflict = await http.dispatch(
            None,
            _post_req(
                "/api/projects/questions/resolve",
                token,
                {
                    "operation_id": "op_q_try1",
                    "project_id": project_id,
                    "question_entry_id": q_entry.id,
                    "expected_revision": q_entry.revision,
                    "answer_value": "RM 25,000",
                },
            ),
        )
        assert r_conflict is not None and r_conflict.status_code == 409
        conflict_json = json.loads(bytes(r_conflict.body))
        assert conflict_json["error"] == "direct_input_conflict"

        r_resolved = await http.dispatch(
            None,
            _post_req(
                "/api/projects/questions/resolve",
                token,
                {
                    "operation_id": "op_q_ok",
                    "project_id": project_id,
                    "question_entry_id": q_entry.id,
                    "expected_revision": q_entry.revision,
                    "answer_value": "RM 25,000",
                    "direct_input_resolution": {
                        "disposition": "mark_unrelated",
                        "observed_source_revision": after_rev,
                        "observed_event_ids": conflict_json["details"]["intervening_event_ids"],
                    },
                },
            ),
        )
        assert r_resolved is not None and r_resolved.status_code == 200
        resolved_json = json.loads(bytes(r_resolved.body))
        assert resolved_json["dispatched"] is False
        decision_id = resolved_json["decision_entry_id"]

        # Same operation_id + different answer -> 409 payload_conflict
        r_payload_conflict = await http.dispatch(
            None,
            _post_req(
                "/api/projects/questions/resolve",
                token,
                {
                    "operation_id": "op_q_ok",
                    "project_id": project_id,
                    "question_entry_id": q_entry.id,
                    "expected_revision": q_entry.revision,
                    "answer_value": "RM 19,000",
                },
            ),
        )
        assert r_payload_conflict is not None and r_payload_conflict.status_code == 409
        assert json.loads(bytes(r_payload_conflict.body))["error"] == "payload_conflict"

        # Different operation_id on resolved question -> 409 already_resolved
        r_already = await http.dispatch(
            None,
            _post_req(
                "/api/projects/questions/resolve",
                token,
                {
                    "operation_id": "op_q_dup",
                    "project_id": project_id,
                    "question_entry_id": q_entry.id,
                    "expected_revision": q_entry.revision,
                    "answer_value": "RM 19,000",
                },
            ),
        )
        assert r_already is not None and r_already.status_code == 409
        assert json.loads(bytes(r_already.body))["error"] == "already_resolved"

        # 6. decisions.correct
        r_corr = await http.dispatch_webui_mutation(
            conn,
            "projects.decision.correct",
            {
                "operation_id": "op_corr_1",
                "project_id": project_id,
                "decision_entry_id": decision_id,
                "expected_revision": 1,
                "new_value": "RM 22,000",
                "reason": "Reserve money for support",
            },
        )
        assert r_corr.status_code == 200
        assert json.loads(bytes(r_corr.body))["dispatched"] is False

        # 7 & 8. artifacts.share + artifacts.revoke
        await _commit_turn(sessions, "websocket:home", title="Home")
        handoff_file = workspace / "deck.txt"
        handoff_file.write_text("Q4 numbers", encoding="utf-8")
        r_share = await http.dispatch_webui_mutation(
            conn,
            "projects.artifact.share",
            {
                "operation_id": "op_share_1",
                "project_id": project_id,
                "target_assignment_id": asg_id,
                "source_session_key": "websocket:home",
                "source_path": str(handoff_file),
                "label": "Deck data",
            },
        )
        assert r_share.status_code == 200
        artifact_id = json.loads(bytes(r_share.body))["artifact"]["id"]

        r_revoke = await http.dispatch_webui_mutation(
            conn,
            "projects.artifact.revoke",
            {
                "operation_id": "op_rev_1",
                "project_id": project_id,
                "artifact_id": artifact_id,
                "reason": "Updated deck",
            },
        )
        assert r_revoke.status_code == 200
        assert json.loads(bytes(r_revoke.body))["artifact"]["status"] == "revoked"

        # 9. assignments.reconnect after /new reset
        sessions.reset_session("websocket:drafting")
        live_meta = sessions.read_saved_source_metadata("websocket:drafting")
        assert live_meta is not None
        r_reconn = await http.dispatch_webui_mutation(
            conn,
            "projects.assignment.reconnect",
            {
                "operation_id": "op_reconn_1",
                "project_id": project_id,
                "assignment_id": asg_id,
                "expected_revision": 1,
                "new_origin": {
                    "store_identity": live_meta.state.store_identity,
                    "session_key": live_meta.state.session_key,
                    "incarnation": live_meta.state.incarnation,
                    "generation": live_meta.state.generation,
                },
            },
        )
        assert r_reconn.status_code == 200
        new_asg_id = json.loads(bytes(r_reconn.body))["assignment"]["id"]

        # 9b. assignments.archive hides the session and keeps its link
        archive_body: dict[str, Any] = {
            "operation_id": "op_archive_1", "project_id": project_id,
            "assignment_id": new_asg_id, "archived": "yes", "expected_revision": 1,
        }
        r_bad = await http.dispatch_webui_mutation(conn, "projects.assignment.archive", archive_body)
        assert r_bad.status_code == 400
        for step, archived in ((1, True), (2, False)):
            r_archive = await http.dispatch_webui_mutation(conn, "projects.assignment.archive", {
                **archive_body, "operation_id": f"op_archive_{step}",
                "archived": archived, "expected_revision": step,
            })
            assert r_archive.status_code == 200
            archived_link = json.loads(bytes(r_archive.body))["assignment"]
            assert archived_link["active"] is True
            assert (archived_link["archived_at"] is not None) is archived

        # 10. assignments.end
        r_end = await http.dispatch_webui_mutation(
            conn,
            "projects.assignment.end",
            {
                "operation_id": "op_end_1",
                "project_id": project_id,
                "assignment_id": new_asg_id,
                "expected_revision": 3,
            },
        )
        assert r_end.status_code == 200
        assert json.loads(bytes(r_end.body))["assignment"]["active"] is False

        # Not found error envelope
        r_404 = await http.dispatch_webui_mutation(
            conn,
            "projects.outcome.create",
            {
                "operation_id": "op_404",
                "project_id": "proj_missing",
                "objective": "Nope",
            },
        )
        assert r_404.status_code == 404
        assert json.loads(bytes(r_404.body))["error"] == "not_found"

        # Invalidation events emitted for committed work mutations
        await asyncio.sleep(0.15)
        assert "work" in invalidated
    finally:
        invalidator.close()
        if getattr(lease, "close", None) is not None:
            await getattr(lease, "close")()


async def test_503_degradation_and_non_owner_http_refusal(tmp_path: Path) -> None:
    store, _sessions, lease, _bus, invalidator, _inv, http, token, _ws = (
        await _setup_http(tmp_path)
    )
    try:
        http.projects_mutations = None
        http.projects_unavailable_detail = "disk offline"
        resp_503 = await http.dispatch(
            None,
            _post_req(
                "/api/projects/create",
                token,
                {"operation_id": "op_503", "name": "Offline"},
            ),
        )
        assert resp_503 is not None and resp_503.status_code == 503
        assert json.loads(bytes(resp_503.body))["error"] == "projects_unavailable"

        # Normal chat/session reads still function
        sessions_resp = await http.dispatch(
            None,
            WsRequest("/api/sessions", Headers({"Authorization": f"Bearer {token}"})),
        )
        assert sessions_resp is not None and sessions_resp.status_code == 200

        # Non-owner mobile identity is refused on HTTP POST even with valid bearer
        non_owner = AccessIdentity(
            installation_id="dev-mobile-1",
            scopes=("chat.read", "chat.write"),
            expires_at=9999999999.0,
            generation=1,
            origin="https://mobile.tail1234.ts.net",
        )
        resp_403 = await http.dispatch(
            _ws_connection(mobile_identity=non_owner),
            _post_req(
                "/api/projects/create",
                token,
                {"operation_id": "op_403", "name": "Denied"},
            ),
        )
        assert resp_403 is not None and resp_403.status_code == 403
        assert json.loads(bytes(resp_403.body))["error"] == "forbidden"
    finally:
        invalidator.close()
        if getattr(lease, "close", None) is not None:
            await getattr(lease, "close")()


async def test_reporting_tool_exposure_gating_in_gateway_runtime(tmp_path: Path) -> None:
    store, sessions, lease, _bus, invalidator, _inv, _http, _token, _ws = (
        await _setup_http(tmp_path)
    )
    try:
        home_key = "websocket:home"
        worker_key = "websocket:linked-worker"
        _home_origin, _ = await _commit_turn(sessions, home_key, title="Home")
        worker_origin, _ = await _commit_turn(sessions, worker_key, title="Research")
        home_meta = sessions.read_saved_source_metadata(home_key)
        worker_meta = sessions.read_saved_source_metadata(worker_key)
        assert home_meta is not None and worker_meta is not None

        proj = await store.create_project(name="Tool Gate")
        await store.link_session(project_id=proj.id, role="Research", origin=worker_origin)

        registry = ToolRegistry()
        attach_reporting_tool(
            registry,
            store,
            home_session_key_provider=lambda: home_key,
        )

        # No RequestContext -> hidden
        assert not any(
            registry.schema_name(s) == REPORTING_TOOL_NAME for s in registry.get_definitions()
        )
        assert registry.dispatch_error(REPORTING_TOOL_NAME) is not None

        # Home session -> hidden
        with request_context(
            RequestContext(
                channel="websocket",
                chat_id="home",
                session_key=home_key,
                source_state=home_meta.state,
            )
        ):
            assert not any(
                registry.schema_name(s) == REPORTING_TOOL_NAME
                for s in registry.get_definitions()
            )
            assert registry.dispatch_error(REPORTING_TOOL_NAME) is not None

        # Linked active worker -> exposed & executable without dispatch error
        with request_context(
            RequestContext(
                channel="websocket",
                chat_id="linked-worker",
                session_key=worker_key,
                source_state=worker_meta.state,
            )
        ):
            assert any(
                registry.schema_name(s) == REPORTING_TOOL_NAME
                for s in registry.get_definitions()
            )
            assert registry.dispatch_error(REPORTING_TOOL_NAME) is None
    finally:
        invalidator.close()
        if getattr(lease, "close", None) is not None:
            await getattr(lease, "close")()


async def test_export_owner_download_bound_and_purge_http_socket_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kohaku.projects import export

    store, _sessions, lease, _bus, invalidator, _inv, http, token, _workspace = await _setup_http(tmp_path)
    try:
        project = await store.create_project(name="Export and purge", project_id="export-me")
        path = f"/api/projects/export?project_id={project.id}"
        request = WsRequest(path, Headers({"Authorization": f"Bearer {token}"}))
        denied = await http.dispatch(None, WsRequest(path, Headers()))
        assert denied is not None and denied.status_code == 401
        downloaded = await http.dispatch(None, request)
        assert downloaded is not None and downloaded.status_code == 200
        assert downloaded.headers["Content-Disposition"] == 'attachment; filename="project-export-me.json"'
        assert downloaded.headers["Cache-Control"] == "no-store"
        assert json.loads(bytes(downloaded.body))["tables"]["projects"][0]["name"] == project.name
        for scopes in (("chat.read", "chat.write"), ("owner", "chat.read", "chat.write")):
            identity = AccessIdentity(installation_id="mobile", scopes=scopes, expires_at=9999999999.0,
                                      generation=1, origin="https://mobile.tail1234.ts.net")
            response = await http.dispatch(_ws_connection(mobile_identity=identity), request)
            assert response is not None and response.status_code == 403
        with monkeypatch.context() as patch:
            patch.setattr(export, "MAX_EXPORT_BYTES", 32)
            response = await http.dispatch(None, request)
            assert response is not None and response.status_code == 413
            assert json.loads(bytes(response.body))["error"] == "export_too_large"
        payload = {"operation_id": "purge-export", "project_id": project.id, "confirm_name": project.name,
                   "expected_revision": project.revision}
        mismatch = await http.dispatch(None, _post_req("/api/projects/purge", token, {**payload, "confirm_name": "wrong"}))
        assert mismatch is not None and mismatch.status_code == 400
        assert json.loads(bytes(mismatch.body))["error"] == "confirmation_mismatch"
        huge = await http.dispatch(None, _post_req("/api/projects/purge", token, {**payload, "extra": "x" * 65536}))
        assert huge is not None and huge.status_code == 413
        non_owner = AccessIdentity(installation_id="mobile", scopes=("chat.read", "chat.write"),
                                   expires_at=9999999999.0, generation=1, origin="https://mobile.tail1234.ts.net")
        forbidden = await http.dispatch(_ws_connection(mobile_identity=non_owner), _post_req("/api/projects/purge", token, payload))
        assert forbidden is not None and forbidden.status_code == 403
        oversized = await http.dispatch_webui_mutation(_ws_connection(), "projects.project.purge",
                                                       {**payload, "extra": "x" * 65536})
        assert oversized.status_code == 413
        assert json.loads(bytes(oversized.body))["error"] == "request_too_large"
        success = await http.dispatch(None, _post_req("/api/projects/purge", token, payload))
        assert success is not None and success.status_code == 200
        assert json.loads(bytes(success.body))["purged"] is True
        replay = await http.dispatch_webui_mutation(_ws_connection(), "projects.project.purge", payload)
        assert replay.status_code == 200 and json.loads(bytes(replay.body))["replayed"] is True
        conflict = await http.dispatch_webui_mutation(_ws_connection(), "projects.project.purge",
                                                     {**payload, "confirm_name": "wrong"})
        assert conflict.status_code == 409 and json.loads(bytes(conflict.body))["error"] == "payload_conflict"
    finally:
        invalidator.close()
        await lease.close()
