"""Tests for WP-4 Mobile `/mobile/v1` parity, authorization, and invalidation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

from websockets.datastructures import Headers
from websockets.http11 import Request as WsRequest

from kohaku.bus.queue import MessageBus
from kohaku.channels.websocket.runtime import WebSocketChannel, WebSocketConfig
from kohaku.projects import (
    ProjectsInvalidationCoordinator,
    ProjectsReadProjection,
    SourceOrigin,
    WorkEntryPayload,
    WorkStore,
)
from kohaku.remote.auth import TokenService
from kohaku.remote.edge import MobileGatewayEdge, OwnerAccessValidator
from kohaku.remote.ipc import OwnerIPCServer
from kohaku.remote.store import RemoteAccessStore
from kohaku.session.manager import SessionManager
from kohaku.session.source_store import SettledTurnSummary
from kohaku.webui.gateway_services import build_gateway_services

ORIGIN = "https://mobile.tail1234.ts.net"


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
    def snapshot(self, session_key: str) -> dict[str, object] | None:
        if session_key == "websocket:acme-1":
            return {
                "state": "running",
                "turn_id": "turn-1",
                "run_id": "run-1",
                "source_incarnation": "inc-1",
                "started_at": 100.0,
                "can_stop": True,
                "working_direction": "Checking support fees",
                "direction_sequence": 1,
            }
        return None


class _FakeApprovalsReader:
    def pending_approvals_for_key(self, session_key: str) -> list[Any]:
        del session_key
        return []


def _mobile_request(path: str, token: str | None = None) -> WsRequest:
    headers = Headers({"Host": "mobile.tail1234.ts.net", "Origin": ORIGIN})
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return WsRequest(path, headers)


def _setup_gateway_and_edge(
    tmp_path: Path,
    *,
    projection: ProjectsReadProjection | None,
    unavailable_detail: str | None = None,
    invalidator: ProjectsInvalidationCoordinator | None = None,
) -> tuple[RemoteAccessStore, TokenService, Any, MobileGatewayEdge, SessionManager]:
    state_dir = tmp_path / "remote-state"
    store = RemoteAccessStore(state_dir)
    store.load_or_create()
    store.set_enabled(True)
    tokens = TokenService(store)
    ipc = OwnerIPCServer(store, tokens=tokens)

    class LocalIPCClient:
        def validate_access(self, token: str) -> dict[str, Any]:
            res = ipc._dispatch(
                {
                    "method": "validate_access",
                    "role": "gateway",
                    "params": {"access_token": token},
                }
            )
            assert res["ok"], res
            return res["result"]

    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    sessions = SessionManager(workspace, sessions_root=tmp_path / "sessions")
    ws_cfg = WebSocketConfig(host="127.0.0.1", token="desktop-secret")

    services = build_gateway_services(
        config=ws_cfg,
        bus=MessageBus(),
        session_manager=sessions,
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
    http = services.http

    async def read_handler(_identity: Any, _query: dict[str, list[str]]) -> dict[str, Any]:
        return http.mobile_read_payload()

    async def api_handler(identity: Any, path: str) -> tuple[int, dict[str, Any]]:
        return await http.mobile_api_payload(
            path,
            owner=bool(getattr(identity, "is_owner", False)),
            installation_id=str(getattr(identity, "installation_id", "") or ""),
        )

    async def standard_handler(
        identity: Any, method: str, path: str
    ) -> tuple[int, dict[str, Any]]:
        return await http.mobile_standard_payload(identity, method, path)

    edge = MobileGatewayEdge(
        OwnerAccessValidator(LocalIPCClient(), cache_ttl=0.0),
        generation_provider=lambda: 1,
        read_handler=read_handler,
        api_handler=api_handler,
        standard_handler=standard_handler,
    )
    return store, tokens, services, edge, sessions


async def test_mobile_v1_desktop_parity_scope_query_and_revocation(
    tmp_path: Path,
) -> None:
    work_store = WorkStore.for_runtime(tmp_path / "data", owner_store_id="owner-main")
    await work_store.initialize()
    proj = await work_store.create_project(name="Acme", purpose="Client quote")
    origin = SourceOrigin(
        store_identity="store-a",
        session_key="websocket:acme-1",
        incarnation="inc-1",
        generation=0,
    )
    asg = await work_store.link_session(origin=origin, project_id=proj.id, role="Research")
    await work_store.seed_fixture_entry(
        project_id=proj.id,
        assignment_id=asg.id,
        kind="result",
        payload=WorkEntryPayload(summary="Three quotes collected"),
    )

    projection = ProjectsReadProjection(
        work_store,
        source_reader=_FakeSourceReader(
            {
                "websocket:acme-1": _FakeSaved(
                    state=_FakeState("store-a", "websocket:acme-1", "inc-1", 0, 2)
                )
            }
        ),
        run_state_reader=_FakeRunStateReader(),
        approvals_reader=_FakeApprovalsReader(),
    )
    access_store, tokens, services, edge, _ = _setup_gateway_and_edge(
        tmp_path, projection=projection
    )
    http = services.http

    owner_pair = tokens.issue_device(
        "install-owner",
        ("chat.read", "chat.write", "owner"),
        device_fingerprint="a" * 64,
        device_generation=1,
        origin=ORIGIN,
    )
    chat_read_pair = tokens.issue_device(
        "install-reader",
        ("chat.read",),
        device_fingerprint="b" * 64,
        device_generation=1,
        origin=ORIGIN,
    )
    media_only_pair = tokens.issue_device(
        "install-media",
        ("media.read",),
        device_fingerprint="c" * 64,
        device_generation=1,
        origin=ORIGIN,
    )

    desktop_token = services.tokens.issue_api_token(300)
    # Desktop response baseline
    desktop_ov = await http.dispatch(
        None,
        WsRequest(
            "/api/projects/overview",
            Headers({"Authorization": f"Bearer {desktop_token}"}),
        ),
    )
    desktop_det = await http.dispatch(
        None,
        WsRequest(
            f"/api/projects/{proj.id}?include_history=true",
            Headers({"Authorization": f"Bearer {desktop_token}"}),
        ),
    )
    assert desktop_ov is not None and desktop_ov.status_code == 200
    assert desktop_det is not None and desktop_det.status_code == 200
    desktop_ov_json = json.loads(desktop_ov.body)
    desktop_det_json = json.loads(desktop_det.body)

    # Mobile /mobile/v1/api matches Desktop for both chat.read-only and owner devices
    for token in (chat_read_pair.access_token, owner_pair.access_token):
        m_ov = await edge.handle(
            None,
            _mobile_request(
                "/mobile/v1/api?path=" + quote("/api/projects/overview", safe=""),
                token,
            ),
        )
        assert m_ov is not None and m_ov.status_code == 200
        m_ov_json = json.loads(m_ov.body)
        assert m_ov_json["projects"] == desktop_ov_json["projects"]
        assert m_ov_json["active_run_count"] == desktop_ov_json["active_run_count"]

        m_det = await edge.handle(
            None,
            _mobile_request(
                "/mobile/v1/api?path="
                + quote(f"/api/projects/{proj.id}?include_history=true", safe=""),
                token,
            ),
        )
        assert m_det is not None and m_det.status_code == 200
        assert json.loads(m_det.body)["project"] == desktop_det_json["project"]

    # Owner /mobile/v1/dispatch also resolves projects.overview.read and projects.detail.read
    d_ov = await edge.handle(
        None,
        _mobile_request(
            "/mobile/v1/dispatch?path=" + quote("/api/projects/overview", safe=""),
            owner_pair.access_token,
        ),
    )
    assert d_ov is not None and d_ov.status_code == 200
    assert json.loads(d_ov.body)["projects"] == desktop_ov_json["projects"]

    # Missing token -> 401
    unauth = await edge.handle(
        None,
        _mobile_request("/mobile/v1/api?path=" + quote("/api/projects/overview", safe="")),
    )
    assert unauth is not None and unauth.status_code == 401

    # Wrong scope (media.read without chat.read) -> 403 scope_denied
    wrong_scope = await edge.handle(
        None,
        _mobile_request(
            "/mobile/v1/api?path=" + quote("/api/projects/overview", safe=""),
            media_only_pair.access_token,
        ),
    )
    assert wrong_scope is not None and wrong_scope.status_code == 403
    assert json.loads(wrong_scope.body)["error"] == "scope_denied"

    # Wrong query params & undeclared mutation routes denied
    for bad_api_path in (
        "/api/projects/overview?include_history=true",
        "/api/projects/overview?unexpected=1",
        "/api/projects/overview/extra",
        f"/api/projects/{proj.id}?limit=10",
        f"/api/projects/{proj.id}/link",
        f"/api/projects/{proj.id}/seed",
    ):
        bad = await edge.handle(
            None,
            _mobile_request(
                "/mobile/v1/api?path=" + quote(bad_api_path, safe=""),
                owner_pair.access_token,
            ),
        )
        assert bad is not None and bad.status_code == 400, bad_api_path

    # Single-segment non-existent project_id is strictly a read-only 404 (never mutates),
    # whereas /mobile/v1/dispatch denies non-declared mutation paths.
    not_found_seed = await edge.handle(
        None,
        _mobile_request(
            "/mobile/v1/api?path=" + quote("/api/projects/seed", safe=""),
            owner_pair.access_token,
        ),
    )
    assert not_found_seed is not None and not_found_seed.status_code == 404
    assert json.loads(not_found_seed.body) == {"error": "project_not_found"}

    bad_dispatch_mutation = await edge.handle(
        None,
        _mobile_request(
            "/mobile/v1/dispatch?path=" + quote(f"/api/projects/{proj.id}/link", safe=""),
            owner_pair.access_token,
        ),
    )
    assert bad_dispatch_mutation is not None and bad_dispatch_mutation.status_code == 403

    # Revocation during delivery blocks response!
    async def revoke_midflight(identity: Any, path: str) -> tuple[int, dict[str, Any]]:
        access_store.revoke_device(identity.installation_id)
        return await http.mobile_api_payload(path)

    edge.api_handler = revoke_midflight
    revoked_midflight = await edge.handle(
        None,
        _mobile_request(
            "/mobile/v1/api?path=" + quote("/api/projects/overview", safe=""),
            chat_read_pair.access_token,
        ),
    )
    assert revoked_midflight is not None and revoked_midflight.status_code == 401
    assert json.loads(revoked_midflight.body)["error"] == "invalid_access"

    # Subsequent request with revoked token -> 401
    revoked_after = await edge.handle(
        None,
        _mobile_request(
            "/mobile/v1/api?path=" + quote("/api/projects/overview", safe=""),
            chat_read_pair.access_token,
        ),
    )
    assert revoked_after is not None and revoked_after.status_code == 401


async def test_mobile_v1_503_degradation_and_ws_invalidation_delivery(
    tmp_path: Path,
) -> None:
    bus = MessageBus()
    coordinator = ProjectsInvalidationCoordinator(bus=bus, coalesce_delay_s=0.01)
    access_store, tokens, services, edge, _ = _setup_gateway_and_edge(
        tmp_path,
        projection=None,
        unavailable_detail="work store offline",
        invalidator=coordinator,
    )
    pair = tokens.issue_device(
        "install-mobile-ws",
        ("chat.read", "chat.write", "owner"),
        device_fingerprint="d" * 64,
        device_generation=1,
        origin=ORIGIN,
    )

    # 503 projects_unavailable passes cleanly through Mobile edge while /mobile/v1/read works
    m_ov = await edge.handle(
        None,
        _mobile_request(
            "/mobile/v1/api?path=" + quote("/api/projects/overview", safe=""),
            pair.access_token,
        ),
    )
    assert m_ov is not None and m_ov.status_code == 503
    assert json.loads(m_ov.body) == {
        "error": "projects_unavailable",
        "detail": "work store offline",
    }

    m_read = await edge.handle(None, _mobile_request("/mobile/v1/read", pair.access_token))
    assert m_read is not None and m_read.status_code == 200
    assert json.loads(m_read.body)["sessions"] == []

    # Mobile WS connection receives projects_invalidated until revoked
    services.endpoint._mobile_edge = edge  # pyright: ignore[reportPrivateUsage]
    services.endpoint._mobile_enabled = None  # pyright: ignore[reportPrivateUsage]

    class FakeMobileWs:
        def __init__(self, req: WsRequest) -> None:
            self.request = req
            self.sent: list[str] = []
            self.closed = False

        async def send(self, raw: str) -> None:
            self.sent.append(raw)

        async def close(self, code: int = 1000, reason: str = "") -> None:
            del code, reason
            self.closed = True

    ws_req = WsRequest(
        "/mobile/v1/ws",
        Headers(
            {
                "Upgrade": "websocket",
                "Connection": "Upgrade",
                "Host": "mobile.tail1234.ts.net",
                "Origin": ORIGIN,
                "Authorization": f"Bearer {pair.access_token}",
            }
        ),
    )
    conn: Any = FakeMobileWs(ws_req)
    deny = await services.endpoint.process_request(conn, ws_req, is_allowed=lambda _: True)
    assert deny is None

    channel = WebSocketChannel(WebSocketConfig(host="127.0.0.1"), bus, gateway=services)
    channel._register_connection_outbound(conn)  # pyright: ignore[reportPrivateUsage]
    coordinator.notify_work_changed(project_id="proj_123")
    await coordinator.flush_now()
    # Allow outbound writer task to drain
    import asyncio

    await asyncio.sleep(0.02)
    assert len(conn.sent) == 1
    assert json.loads(conn.sent[0]) == {
        "event": "projects_invalidated",
        "reason": "work",
        "project_ids": ["proj_123"],
    }

    # Revoke mobile device -> next invalidation frame is dropped instead of delivered!
    access_store.revoke_device("install-mobile-ws")
    coordinator.notify_work_changed(project_id="proj_456")
    await coordinator.flush_now()
    await asyncio.sleep(0.02)
    assert len(conn.sent) == 1
