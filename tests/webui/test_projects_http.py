"""Tests for WP-4 Desktop HTTP routes, graceful degradation, sidebar home key, and WS invalidation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from websockets.datastructures import Headers
from websockets.http11 import Request as WsRequest

from kohaku.bus.outbound_events import ExternalApprovalEvent, RunStateEvent, SessionUpdatedEvent
from kohaku.bus.queue import MessageBus
from kohaku.bus.runtime_events import PlanStateChanged, RuntimeEventContext, TurnCompleted
from kohaku.channels.websocket.runtime import WebSocketChannel, WebSocketConfig
from kohaku.projects import (
    ProjectsInvalidationCoordinator,
    ProjectsReadProjection,
    SourceOrigin,
    WorkEntryPayload,
    WorkStore,
)
from kohaku.session.manager import SessionManager
from kohaku.session.source_store import SettledTurnSummary
from kohaku.webui.gateway_services import build_gateway_services


@dataclass(frozen=True)
class _FakeState:
    store_identity: str
    session_key: str
    incarnation: str
    generation: int
    revision: int


@dataclass(frozen=True)
class _FakeSaved:
    state: _FakeState
    webui: bool = True
    workspace_scope: object = None
    workspace_scope_present: bool = False
    last_settled_turn: SettledTurnSummary | None = None
    recovery_required: bool = False
    has_execution_lease: bool = False


class _FakeSourceReader:
    def __init__(self, records: dict[str, _FakeSaved]) -> None:
        self._records = records

    def read_saved_source_metadata(self, key: str) -> _FakeSaved | None:
        return self._records.get(key)


class _FakeRunStateReader:
    def __init__(self, states: dict[str, dict[str, object]]) -> None:
        self._states = states

    def snapshot(self, session_key: str) -> dict[str, object] | None:
        return self._states.get(session_key)


class _FakeApprovalsReader:
    def pending_approvals_for_key(self, session_key: str) -> list[Any]:
        del session_key
        return []


def _services(
    tmp_path: Path,
    *,
    projection: ProjectsReadProjection | None = None,
    unavailable_detail: str | None = None,
    invalidator: ProjectsInvalidationCoordinator | None = None,
    session_manager: SessionManager | None = None,
    stop_target_for_key: Any = None,
    run_state_for_key: Any = None,
) -> tuple[Any, str]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    cfg = WebSocketConfig(host="127.0.0.1", token="secret-token")
    services = build_gateway_services(
        config=cfg,
        bus=MessageBus(),
        session_manager=session_manager,
        stop_target_for_key=stop_target_for_key,
        run_state_for_key=run_state_for_key,
        workspace_path=workspace,
        default_restrict_to_workspace=True,
        config_path=tmp_path / "config.json",
        runtime_model_name=lambda: "claude-sonnet-4-5",
        runtime_surface="browser",
        runtime_capabilities_overrides={},
        projects_projection=projection,
        projects_unavailable_detail=unavailable_detail,
        projects_invalidator=invalidator,
    )
    api_token = services.tokens.issue_api_token(300)
    return services, api_token


def _authed_request(path: str, token: str | None = "secret-token") -> WsRequest:
    headers = Headers()
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return WsRequest(path, headers)


async def test_projects_http_routes_pagination_detail_validation_and_no_write_routes(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path / "data", owner_store_id="owner-main")
    await store.initialize()

    p1 = await store.create_project(name="Acme", purpose="Proposal")
    p2 = await store.create_project(name="Kohaku", purpose="Core")
    p3 = await store.create_project(name="Old", archived=True)
    origin = SourceOrigin(
        store_identity="store-a",
        session_key="websocket:acme-1",
        incarnation="inc-1",
        generation=0,
    )
    old_asg = await store.link_session(origin=origin, project_id=p1.id, role="Research")
    new_origin = SourceOrigin(
        store_identity="store-a",
        session_key="websocket:acme-1",
        incarnation="inc-2",
        generation=1,
    )
    await store.link_session(
        origin=new_origin,
        project_id=p1.id,
        role="Research v2",
        retire_existing=True,
    )
    await store.seed_fixture_entry(
        project_id=p1.id,
        assignment_id=old_asg.id,
        kind="result",
        payload=WorkEntryPayload(summary="Initial notes"),
    )

    projection = ProjectsReadProjection(
        store,
        source_reader=_FakeSourceReader(
            {
                "websocket:acme-1": _FakeSaved(
                    state=_FakeState("store-a", "websocket:acme-1", "inc-2", 1, 1)
                )
            }
        ),
        run_state_reader=_FakeRunStateReader({}),
        approvals_reader=_FakeApprovalsReader(),
    )
    services, token = _services(tmp_path, projection=projection)
    http = services.http

    # Unauthorized rejected
    unauth = await http.dispatch(None, _authed_request("/api/projects/overview", token=None))
    assert unauth is not None and unauth.status_code == 401

    # Paginated overview
    res1 = await http.dispatch(None, _authed_request("/api/projects/overview?limit=1", token))
    assert res1 is not None and res1.status_code == 200
    body1 = json.loads(res1.body)
    assert body1["total_projects"] == 2
    assert len(body1["projects"]) == 1
    assert body1["projects"][0]["id"] == p1.id
    assert body1["next_cursor"] is not None

    res2 = await http.dispatch(
        None,
        _authed_request(f"/api/projects/overview?limit=1&cursor={body1['next_cursor']}", token),
    )
    assert res2 is not None and res2.status_code == 200
    body2 = json.loads(res2.body)
    assert [p["id"] for p in body2["projects"]] == [p2.id]
    assert body2["next_cursor"] is None

    res_arch = await http.dispatch(
        None,
        _authed_request("/api/projects/overview?include_archived=true", token),
    )
    assert res_arch is not None and res_arch.status_code == 200
    assert [p["id"] for p in json.loads(res_arch.body)["projects"]] == [p1.id, p2.id, p3.id]

    # Detail route with and without history
    det_no_hist = await http.dispatch(
        None, _authed_request(f"/api/projects/{p1.id}", token)
    )
    assert det_no_hist is not None and det_no_hist.status_code == 200
    assert json.loads(det_no_hist.body)["historical_assignments"] == []

    det_hist = await http.dispatch(
        None, _authed_request(f"/api/projects/{p1.id}?include_history=true", token)
    )
    assert det_hist is not None and det_hist.status_code == 200
    hist_body = json.loads(det_hist.body)
    assert len(hist_body["historical_assignments"]) == 1
    assert hist_body["historical_assignments"][0]["assignment_id"] == old_asg.id

    # 404 project_not_found
    missing = await http.dispatch(None, _authed_request("/api/projects/proj_missing", token))
    assert missing is not None and missing.status_code == 404
    assert json.loads(missing.body) == {"error": "project_not_found"}

    # Bad query params rejected
    for bad_path in (
        "/api/projects/overview?limit=0",
        "/api/projects/overview?limit=101",
        "/api/projects/overview?limit=abc",
        "/api/projects/overview?cursor=bad",
        "/api/projects/overview?include_archived=maybe",
        "/api/projects/overview?extra=1",
        f"/api/projects/{p1.id}?include_history=maybe",
        f"/api/projects/{p1.id}?limit=10",
    ):
        bad = await http.dispatch(None, _authed_request(bad_path, token))
        assert bad is not None and bad.status_code == 400, bad_path

    # No production work-write GET / legacy unimplemented routes succeed here
    for disallowed_path in (
        "/api/projects",
        "/api/projects/seed",
        f"/api/projects/{p1.id}/link",
        f"/api/projects/{p1.id}/outcomes",
    ):
        denied = await http.dispatch(None, _authed_request(disallowed_path, token))
        assert denied is not None and denied.status_code == 404, disallowed_path

    # Mutation routes refuse GET HTTP requests with 405
    denied_get = await http.dispatch(None, _authed_request("/api/projects/create", token))
    assert denied_get is not None and denied_get.status_code == 405


async def test_work_store_failure_degrades_projects_to_503_while_chat_and_stop_work(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    sessions = SessionManager(workspace, sessions_root=tmp_path / "sessions")

    stop_calls: list[str] = []

    def stop_target_for_key(key: str) -> dict[str, object]:
        stop_calls.append(key)
        return {
            "chat_id": "chat-1",
            "source_incarnation": "inc-1",
            "turn_id": "turn-1",
            "run_id": "run-1",
        }

    def run_state_for_key(key: str) -> dict[str, object]:
        return {
            "state": "running",
            "turn_id": "turn-1",
            "run_id": "run-1",
            "source_incarnation": "inc-1",
            "started_at": 100.0,
            "can_stop": True,
            "can_steer": True,
        }

    # Case 1: WorkStore failed at startup (projection is None)
    services, token = _services(
        tmp_path,
        projection=None,
        unavailable_detail="corrupt work.db",
        session_manager=sessions,
        stop_target_for_key=stop_target_for_key,
        run_state_for_key=cast(Any, run_state_for_key),
    )
    http = services.http

    ov = await http.dispatch(None, _authed_request("/api/projects/overview", token))
    assert ov is not None and ov.status_code == 503
    assert json.loads(ov.body) == {
        "error": "projects_unavailable",
        "detail": "corrupt work.db",
    }

    det = await http.dispatch(None, _authed_request("/api/projects/proj_1", token))
    assert det is not None and det.status_code == 503
    assert json.loads(det.body)["error"] == "projects_unavailable"

    # Ordinary chat list and Stop target remain 100% functional
    chat_res = await http.dispatch(None, _authed_request("/api/sessions", token))
    assert chat_res is not None and chat_res.status_code == 200
    assert http.stop_target_for_key is not None
    assert http.stop_target_for_key("websocket:chat-1")["run_id"] == "run-1"
    assert stop_calls == ["websocket:chat-1"]

    # Case 2: WorkStore initialized, then DB file becomes corrupt/unreadable during read
    store = WorkStore.for_runtime(tmp_path / "data", owner_store_id="owner-main")
    await store.initialize()
    store.db_path.write_text("not a sqlite database", encoding="utf-8")
    broken_proj = ProjectsReadProjection(store)
    services2, token2 = _services(tmp_path, projection=broken_proj, session_manager=sessions)
    ov2 = await services2.http.dispatch(None, _authed_request("/api/projects/overview", token2))
    assert ov2 is not None and ov2.status_code == 503
    assert json.loads(ov2.body)["error"] == "projects_unavailable"


async def test_projects_invalidated_coalescing_and_non_blocking_bus_subscriber(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path / "data", owner_store_id="owner-main")
    await store.initialize()

    proj = await store.create_project(name="Acme")
    await store.link_session(
        origin=SourceOrigin(
            store_identity="store-a",
            session_key="websocket:acme-chat",
            incarnation="inc-1",
            generation=0,
        ),
        project_id=proj.id,
        role="Research",
    )

    bus = MessageBus()
    emitted: list[tuple[str, list[str] | None]] = []

    async def capture(reason: str, project_ids: list[str] | None) -> None:
        emitted.append((reason, project_ids))

    coordinator = ProjectsInvalidationCoordinator(
        bus=bus,
        work_store=store,
        emitter=cast(Any, capture),
        coalesce_delay_s=0.02,
    )
    stop_sub = coordinator.start()

    try:
        # 1. Burst of direction + plan + settlement for linked chat coalesces into one hint
        ctx_linked = RuntimeEventContext("websocket", "acme-chat", "websocket:acme-chat")
        coordinator.observe_outbound(
            "websocket:acme-chat",
            RunStateEvent(
                run_state={
                    "state": "running",
                    "turn_id": "t1",
                    "run_id": "r1",
                    "source_incarnation": "inc-1",
                    "started_at": 1.0,
                    "can_stop": True,
                    "can_steer": True,
                    "working_direction": "Step 1",
                    "direction_sequence": 1,
                }
            ),
        )
        coordinator.observe_outbound(
            "websocket:acme-chat",
            RunStateEvent(
                run_state={
                    "state": "running",
                    "turn_id": "t1",
                    "run_id": "r1",
                    "source_incarnation": "inc-1",
                    "started_at": 1.0,
                    "can_stop": True,
                    "can_steer": True,
                    "working_direction": "Step 2 (secret prose)",
                    "direction_sequence": 2,
                }
            ),
        )
        await bus.publish(
            PlanStateChanged(context=ctx_linked, items=({"title": "Secret plan", "status": "in_progress"},))
        )
        await bus.publish(TurnCompleted(context=ctx_linked))
        await coordinator.flush_now()

        assert len(emitted) == 1
        assert emitted[0] == ("settlement", [proj.id])

        # 2. Unlinked ordinary chat events emit NOTHING
        emitted.clear()
        ctx_unlinked = RuntimeEventContext("websocket", "ordinary-chat", "websocket:ordinary-chat")
        await bus.publish(TurnCompleted(context=ctx_unlinked))
        await coordinator.flush_now()
        assert emitted == []

        # 3. Approval & access events map to exact reasons and project_ids
        coordinator.observe_outbound(
            "websocket:acme-chat",
            ExternalApprovalEvent(approval_id="appr-1"),
        )
        await coordinator.flush_now()
        assert emitted == [("approval", [proj.id])]

        emitted.clear()
        coordinator.observe_outbound(
            "websocket:acme-chat",
            SessionUpdatedEvent(scope="workspace_scope"),
        )
        await coordinator.flush_now()
        assert emitted == [("access", [proj.id])]

        # 4. Work change global refresh emits project_ids=None
        emitted.clear()
        coordinator.notify_work_changed()
        await coordinator.flush_now()
        assert emitted == [("work", None)]

        # 5. Wired WebSocketChannel emits content-free frame to Desktop & Mobile connections
        services, _ = _services(tmp_path, invalidator=coordinator)
        channel = WebSocketChannel(WebSocketConfig(host="127.0.0.1"), bus, gateway=services)
        sent_frames: list[dict[str, Any]] = []

        class FakeConn:
            pass

        conn_desktop = FakeConn()
        conn_mobile = FakeConn()
        services.endpoint.webui_connections.add(cast(Any, conn_desktop))
        services.endpoint.protocol_connections.add(cast(Any, conn_mobile))

        async def fake_send_event(_conn: Any, event: str, **fields: Any) -> None:
            sent_frames.append({"event": event, **fields})

        channel.webui_send_event = fake_send_event  # type: ignore[method-assign]
        coordinator.notify_work_changed(project_id=proj.id)
        await coordinator.flush_now()
        assert len(sent_frames) == 2
        for frame in sent_frames:
            assert frame == {
                "event": "projects_invalidated",
                "reason": "work",
                "project_ids": [proj.id],
            }
    finally:
        stop_sub()


async def test_sidebar_state_accepts_and_persists_home_session_key(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr("kohaku.config.paths.get_data_dir", lambda: tmp_path)
    services, token = _services(tmp_path)
    http = services.http

    # Default includes home_session_key: null
    res_default = await http.dispatch(None, _authed_request("/api/webui/sidebar-state", token))
    assert res_default is not None and res_default.status_code == 200
    assert json.loads(res_default.body)["home_session_key"] is None

    # Update via mutation path persists trimmed home_session_key
    class FakeConn:
        request = SimpleNamespace(headers=Headers())

    res_update = await http.dispatch_webui_mutation(
        FakeConn(),
        "sidebar.update",
        {"state": {"home_session_key": "  websocket:kohaku-home-1  "}},
    )
    assert res_update.status_code == 200
    assert json.loads(res_update.body)["home_session_key"] == "websocket:kohaku-home-1"

    # Re-read persists across calls and supports explicit clear to null
    res_read = await http.dispatch(None, _authed_request("/api/webui/sidebar-state", token))
    assert res_read is not None and res_read.status_code == 200
    assert json.loads(res_read.body)["home_session_key"] == "websocket:kohaku-home-1"

    res_clear = await http.dispatch_webui_mutation(
        FakeConn(),
        "sidebar.update",
        {"state": {"home_session_key": None}},
    )
    assert res_clear.status_code == 200
    assert json.loads(res_clear.body)["home_session_key"] is None
