from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest
from websockets.datastructures import Headers

from kohaku.config.loader import get_config_path, load_config, save_config
from kohaku.config.schema import Config, ModelPresetConfig
from kohaku.webui.http_utils import http_json_response
from kohaku.webui.mcp_presets_api import custom_mcp_action
from kohaku.webui.settings_routes import WebUISettingsRouter
from kohaku.webui.settings_services import WebUISettingsServices


def _router(
    *,
    authorized: bool = True,
    config_path: Path | None = None,
    mcp_runtime_status: Callable[[], Mapping[str, str]] | None = None,
    mcp_reload: Callable[[], Awaitable[dict[str, object]]] | None = None,
    rename_model_preset: Callable[[str, str], int] | None = None,
    refresh_runtime_config: Callable[[], None] | None = None,
) -> WebUISettingsRouter:
    return WebUISettingsRouter(
        settings=WebUISettingsServices.create(
            config_path or get_config_path(),
            rename_model_preset=rename_model_preset,
            refresh_runtime_config=refresh_runtime_config,
        ),
        bus=SimpleNamespace(),
        logger=SimpleNamespace(exception=lambda *_args: None),
        check_api_token=lambda _request: authorized,
        parse_query=lambda path: parse_qs(urlsplit(path).query),
        json_response=http_json_response,
        error_response=lambda status, message: http_json_response(
            {"error": message},
            status=status,
        ),
        runtime_surface="browser",
        runtime_capabilities={},
        mcp_runtime_status=mcp_runtime_status,
        mcp_reload=mcp_reload,
        mcp_oauth_redirect_uri=lambda _request: "https://gateway.example/auth/mcp/callback",
    )


def _mutation_request(path: str, payload: dict[str, object]) -> SimpleNamespace:
    request = SimpleNamespace(path=path, headers=Headers())
    request._nanobot_webui_mutation_request = True
    request._nanobot_webui_mutation_payload = payload
    request._nanobot_trusted_proxy_authenticated = True
    return request


@pytest.mark.asyncio
async def test_mcp_list_serializes_local_runtime_failure_snapshot(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    custom_mcp_action(
        "custom",
        {
            "name": ["team-docs"],
            "transport": ["streamableHttp"],
            "url": ["https://mcp.example.com/mcp"],
        },
        config_path=config_path,
    )
    snapshot_calls = 0

    def runtime_snapshot() -> Mapping[str, str]:
        nonlocal snapshot_calls
        snapshot_calls += 1
        return {"team-docs": "failed"}

    router = _router(
        config_path=config_path,
        mcp_runtime_status=runtime_snapshot,
    )
    request = SimpleNamespace(
        path="/api/settings/mcp-presets",
        headers=Headers(),
    )

    response = await router.dispatch(None, request, "/api/settings/mcp-presets")

    assert response is not None
    assert response.status_code == 200
    payload = json.loads(response.body)
    row = next(item for item in payload["presets"] if item["name"] == "team-docs")
    assert row["status"] == "configured"
    assert row["runtime_status"] == "failed"
    assert b'"runtime_status": "failed"' in response.body
    assert snapshot_calls == 1


@pytest.mark.asyncio
async def test_usage_query_runs_off_the_event_loop(monkeypatch) -> None:
    calling_thread = threading.get_ident()
    worker_threads: list[int] = []

    def usage_payload(**_kwargs):
        worker_threads.append(threading.get_ident())
        return {"days": []}

    monkeypatch.setattr("kohaku.webui.settings_routes.settings_usage_payload", usage_payload)
    request = SimpleNamespace(path="/api/settings/usage", headers=Headers())

    response = await _router().dispatch(None, request, request.path)

    assert response is not None
    assert response.status_code == 200
    assert worker_threads and worker_threads[0] != calling_thread


@pytest.mark.asyncio
async def test_usage_query_forwards_quota_flags(monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    def usage_payload(**kwargs):
        calls.append(dict(kwargs))
        return {"days": [], "provider_quotas": []} if kwargs.get("include_quotas") else {"days": []}

    monkeypatch.setattr("kohaku.webui.settings_routes.settings_usage_payload", usage_payload)

    plain = SimpleNamespace(path="/api/settings/usage", headers=Headers())
    plain_resp = await _router().dispatch(None, plain, plain.path)
    assert plain_resp is not None and plain_resp.status_code == 200
    assert "include_quotas" not in calls[-1]

    with_quotas = SimpleNamespace(
        path="/api/settings/usage?include_quotas=1&refresh=1", headers=Headers()
    )
    quota_resp = await _router().dispatch(None, with_quotas, "/api/settings/usage")
    assert quota_resp is not None and quota_resp.status_code == 200
    assert calls[-1]["include_quotas"] is True
    assert calls[-1]["refresh_quotas"] is True


@pytest.mark.asyncio
async def test_full_settings_query_runs_off_the_event_loop(monkeypatch) -> None:
    calling_thread = threading.get_ident()
    worker_threads: list[int] = []
    router = _router()

    def settings_response():
        worker_threads.append(threading.get_ident())
        return http_json_response({"ok": True})

    monkeypatch.setattr(router, "_handle_settings", settings_response)
    request = SimpleNamespace(path="/api/settings", headers=Headers())

    response = await router.dispatch(None, request, request.path)

    assert response is not None
    assert response.status_code == 200
    assert worker_threads and worker_threads[0] != calling_thread


@pytest.mark.asyncio
async def test_mcp_reload_callback_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()

    async def reload_mcp() -> dict[str, object]:
        started.set()
        await asyncio.Event().wait()
        return {"ok": True}

    monkeypatch.setattr(
        "kohaku.webui.settings_routes._MCP_RELOAD_TIMEOUT_SECONDS",
        0.01,
    )
    router = _router(mcp_reload=reload_mcp)

    result = await router._reload_mcp_runtime()

    assert started.is_set()
    assert result == {
        "ok": False,
        "message": "MCP hot reload timed out. Restart Kohaku to pick up changes.",
        "requires_restart": True,
    }


@pytest.mark.asyncio
async def test_mcp_oauth_start_uses_gateway_callback_and_requires_api_auth(monkeypatch) -> None:
    config = SimpleNamespace(
        type="streamableHttp",
        auth="oauth",
        url="https://app.xmind.com/api/mcp",
    )
    monkeypatch.setattr(
        "kohaku.webui.settings_routes.ensure_mcp_oauth_server",
        lambda _query, *, config_path=None, discovered_oauth=False: ("xmind", config),
    )
    router = _router()
    start = AsyncMock(return_value={
        "status": "authorization_required",
        "flow_id": "flow-123",
        "name": "xmind",
        "authorization_url": "https://xmind.example/authorize?state=state-123",
    })
    router._mcp_oauth = SimpleNamespace(start=start)
    request = _mutation_request(
        "/api/settings/mcp-oauth/start",
        {"name": "xmind"},
    )

    response = await router.dispatch(None, request, "/api/settings/mcp-oauth/start")

    assert response is not None
    assert response.status_code == 200
    assert json.loads(response.body)["flow_id"] == "flow-123"
    start.assert_awaited_once_with(
        "xmind",
        config,
        "https://gateway.example/auth/mcp/callback",
        reload_mcp=ANY,
        reset_credentials=False,
    )

    denied = _router(authorized=False)
    denied_response = await denied.dispatch(None, request, "/api/settings/mcp-oauth/start")
    assert denied_response is not None
    assert denied_response.status_code == 401

    failed = _router()
    failed._mcp_oauth = SimpleNamespace(
        start=AsyncMock(side_effect=RuntimeError("upstream secret response"))
    )
    failed_response = await failed.dispatch(None, request, "/api/settings/mcp-oauth/start")
    assert failed_response is not None
    assert failed_response.status_code == 500
    assert json.loads(failed_response.body) == {"error": "MCP OAuth start failed"}
    assert b"upstream secret response" not in failed_response.body


@pytest.mark.asyncio
async def test_mcp_oauth_callback_is_state_authenticated_and_returns_close_page() -> None:
    router = _router(authorized=False)
    submit = MagicMock(return_value="xmind")
    router._mcp_oauth = SimpleNamespace(submit_callback=submit)
    request = SimpleNamespace(
        path="/auth/mcp/callback?code=oauth-code&state=state-123",
        headers=Headers(),
    )

    response = await router.dispatch(None, request, "/auth/mcp/callback")

    assert response is not None
    assert response.status_code == 200
    assert response.headers["Content-Type"] == "text/html; charset=utf-8"
    assert response.headers["Cache-Control"] == "no-store"
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert b"window.close" in response.body
    assert b"Authorization received" in response.body
    assert b"oauth-code" not in response.body
    submit.assert_called_once_with(state="state-123", code="oauth-code", error=None)


@pytest.mark.asyncio
async def test_mcp_oauth_manual_completion_reads_websocket_payload() -> None:
    callback_url = (
        "http://127.0.0.1:8765/auth/mcp/callback?code=oauth-code&state=state-123"
    )
    router = _router()
    submit = MagicMock(
        return_value={
            "flow_id": "flow-123",
            "name": "linear",
            "status": "connecting",
            "expires_in": 299,
            "completion_input": "callback_url",
        }
    )
    router._mcp_oauth = SimpleNamespace(submit_callback_url=submit)
    request = _mutation_request(
        "/api/settings/mcp-oauth/complete",
        {"flow_id": "flow-123", "callback_url": callback_url},
    )

    response = await router.dispatch(None, request, "/api/settings/mcp-oauth/complete")

    assert response is not None
    assert response.status_code == 200
    assert json.loads(response.body)["status"] == "connecting"
    assert b"oauth-code" not in response.body
    submit.assert_called_once_with(flow_id="flow-123", callback_url=callback_url)

    denied = _router(authorized=False)
    denied_response = await denied.dispatch(
        None,
        request,
        "/api/settings/mcp-oauth/complete",
    )
    assert denied_response is not None
    assert denied_response.status_code == 401


@pytest.mark.parametrize(
    ("provider", "authorization_response"),
    [
        ("xai_grok", "secret"),
        (
            "openai_codex",
            "http://localhost:1455/auth/callback?code=secret&state=test",
        ),
    ],
)
@pytest.mark.asyncio
async def test_oauth_completion_reads_websocket_payload(
    monkeypatch,
    provider: str,
    authorization_response: str,
) -> None:
    captured: dict[str, object] = {}

    def complete(
        query,
        authorization_response=None,
        *,
        oauth_flows=None,
        config_path=None,
    ):
        captured.update(query=query, authorization_response=authorization_response)
        return {
            "status": "pending",
            "provider": provider,
            "flow_id": "flow-123",
        }

    monkeypatch.setattr("kohaku.webui.settings_routes.complete_oauth_provider", complete)
    router = _router()
    request = _mutation_request(
        "/api/settings/provider/oauth-login/complete",
        {
            "provider": provider,
            "flow_id": "flow-123",
            "authorization_response": authorization_response,
        },
    )

    response = await router.dispatch(
        None,
        request,
        "/api/settings/provider/oauth-login/complete",
    )

    assert response is not None
    assert response.status_code == 200
    assert json.loads(response.body) == {
        "status": "pending",
        "provider": provider,
        "flow_id": "flow-123",
    }
    assert captured == {
        "query": {"provider": [provider], "flow_id": ["flow-123"]},
        "authorization_response": authorization_response,
    }
    assert request.path == "/api/settings/provider/oauth-login/complete"
    assert not request.headers


@pytest.mark.parametrize(
    ("route_path", "function_name", "payload", "expected_query"),
    [
        (
            "/api/settings/update",
            "update_agent_settings",
            {"model_preset": "Codex"},
            {"model_preset": ["Codex"]},
        ),
        (
            "/api/settings/model-configurations/create",
            "create_model_configuration",
            {"name": "Codex", "model": "openai-codex/gpt-5.6"},
            {"name": ["Codex"], "model": ["openai-codex/gpt-5.6"]},
        ),
        (
            "/api/settings/model-configurations/delete",
            "delete_model_configuration",
            {"name": "spare"},
            {"name": ["spare"]},
        ),
        (
            "/api/settings/model-configurations/migrate",
            "migrate_model_configurations",
            {},
            {},
        ),
        (
            "/api/settings/model-call-order/update",
            "update_model_call_order",
            {"order": ["backup"]},
            {"order": ['["backup"]']},
        ),
        (
            "/api/settings/provider/create",
            "create_provider_settings",
            {"name": "team", "api_base": "https://llm.example/v1"},
            {"name": ["team"], "api_base": ["https://llm.example/v1"]},
        ),
        (
            "/api/settings/provider/update",
            "update_provider_settings",
            {"provider": "team", "api_base": "https://llm.example/v2"},
            {"provider": ["team"], "api_base": ["https://llm.example/v2"]},
        ),
    ],
)
@pytest.mark.asyncio
async def test_runtime_config_mutation_routes_refresh_live_runtime(
    monkeypatch,
    route_path: str,
    function_name: str,
    payload: dict[str, object],
    expected_query: dict[str, list[str]],
) -> None:
    captured: dict[str, object] = {}
    refresh_runtime_config = MagicMock()

    def mutate(query, *, config_path=None):
        captured["query"] = query
        return {"routed": function_name}

    monkeypatch.setattr(f"kohaku.webui.settings_routes.{function_name}", mutate)
    request = _mutation_request(route_path, payload)

    response = await _router(
        refresh_runtime_config=refresh_runtime_config,
    ).dispatch(None, request, route_path)

    assert response is not None
    assert response.status_code == 200
    assert json.loads(response.body)["routed"] == function_name
    assert captured["query"] == expected_query
    refresh_runtime_config.assert_called_once_with()


async def test_delete_provider_route_guards_references_and_persists_removal(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config = Config.model_validate({
        "providers": {
            "openai": {"apiKey": "sk-built-in", "apiKeys": ["sk-pool"], "apiBase": "https://openai.example/v1"},
            "custom-team": {"apiKey": "sk-team", "apiBase": "https://gateway.example/v1"},
        },
    })
    config.model_presets["Team model"] = ModelPresetConfig(
        model="custom-team/example-model", provider="auto",
    )
    save_config(config, config_path)
    original = config_path.read_bytes()
    refresh_runtime_config = MagicMock()
    router = _router(config_path=config_path, refresh_runtime_config=refresh_runtime_config)
    path = "/api/settings/provider/delete"
    request = _mutation_request(path, {"provider": "custom-team"})

    denied = await router.dispatch(None, SimpleNamespace(path=path, headers=Headers()), path)
    assert denied is not None and denied.status_code == 405
    conflict = await router.dispatch(None, request, path)
    assert conflict is not None and conflict.status_code == 409
    assert "Team model" in json.loads(conflict.body)["error"]
    assert config_path.read_bytes() == original
    refresh_runtime_config.assert_not_called()

    del config.model_presets["Team model"]
    save_config(config, config_path)
    removed = await router.dispatch(None, request, path)
    assert removed is not None and removed.status_code == 200
    assert "custom-team" not in {row["name"] for row in json.loads(removed.body)["providers"]}
    assert "custom-team" not in (load_config(config_path).providers.model_extra or {})
    assert b"sk-team" not in config_path.read_bytes()
    refresh_runtime_config.assert_called_once_with()

    built_in = await router.dispatch(None, _mutation_request(path, {"provider": "openai"}), path)
    assert built_in is not None and built_in.status_code == 200
    openai = next(row for row in json.loads(built_in.body)["providers"] if row["name"] == "openai")
    assert not openai["configured"]
    assert load_config(config_path).providers.openai == Config().providers.openai
    assert refresh_runtime_config.call_count == 2


async def test_provider_model_toggle_route_persists_and_refreshes_runtime(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.local_manager.api_base = "http://127.0.0.1:8082/v1"
    save_config(config, config_path)
    refresh_runtime_config = MagicMock()
    router = _router(config_path=config_path, refresh_runtime_config=refresh_runtime_config)
    path = "/api/settings/provider-models/toggle"
    payload = {"provider": "local_manager", "model": "profile-32k", "contextWindowTokens": 32768}

    response = await router.dispatch(None, _mutation_request(path, {**payload, "enabled": True}), path)

    assert response is not None
    assert response.status_code == 200
    settings = json.loads(response.body)
    assert settings["model_call_order"] == ["profile-32k"]
    assert settings["agent"]["context_window_tokens"] == 32768
    refresh_runtime_config.assert_called_once_with()

    response = await router.dispatch(None, _mutation_request(path, {**payload, "enabled": False}), path)

    assert response is not None
    assert response.status_code == 409
    assert json.loads(response.body)["error"] == "at least one model must remain enabled"
    refresh_runtime_config.assert_called_once_with()


@pytest.mark.asyncio
async def test_model_update_route_forwards_session_rename_dependency(monkeypatch) -> None:
    rename_model_preset = MagicMock(return_value=2)
    refresh_runtime_config = MagicMock()
    captured: dict[str, object] = {}

    def update(query, *, config_path=None, rename_model_preset=None):
        captured.update(query=query, rename_model_preset=rename_model_preset)
        return {"updated": True}

    monkeypatch.setattr("kohaku.webui.settings_routes.update_model_configuration", update)
    path = "/api/settings/model-configurations/update"
    request = _mutation_request(path, {"name": "openai", "new_name": "Codex"})

    response = await _router(
        rename_model_preset=rename_model_preset,
        refresh_runtime_config=refresh_runtime_config,
    ).dispatch(
        None,
        request,
        path,
    )

    assert response is not None
    assert response.status_code == 200
    assert captured == {
        "query": {"name": ["openai"], "new_name": ["Codex"]},
        "rename_model_preset": rename_model_preset,
    }
    refresh_runtime_config.assert_called_once_with()


@pytest.mark.asyncio
async def test_settings_get_mutation_route_is_method_not_allowed() -> None:
    path = "/api/settings/provider/update"
    request = SimpleNamespace(
        path=f"{path}?provider=openrouter&api_key=must-not-run",
        headers=Headers(),
    )

    response = await _router().dispatch(None, request, path)

    assert response is not None
    assert response.status_code == 405
    assert json.loads(response.body) == {
        "error": "WebUI mutations require an authenticated WebSocket"
    }


@pytest.mark.parametrize(
    ("update_info", "expected"),
    [
        (None, {"updateAvailable": None}),
        (
            {
                "currentVersion": "1.2.0",
                "latestVersion": "1.3.0",
                "releaseUrl": "https://github.com/JadenChun/nanobot-custom/releases",
            },
            {
                "updateAvailable": {
                    "currentVersion": "1.2.0",
                    "latestVersion": "1.3.0",
                    "releaseUrl": "https://github.com/JadenChun/nanobot-custom/releases",
                }
            },
        ),
    ],
)
@pytest.mark.asyncio
async def test_version_check_route_returns_stable_payload(
    monkeypatch: pytest.MonkeyPatch,
    update_info: dict[str, str] | None,
    expected: dict[str, object],
) -> None:
    monkeypatch.setattr(
        "kohaku.webui.settings_routes.check_for_update",
        lambda: update_info,
    )
    request = SimpleNamespace(path="/api/settings/version-check", headers=Headers())

    response = await _router().dispatch(None, request, request.path)

    assert response is not None
    assert response.status_code == 200
    assert json.loads(response.body) == expected


@pytest.mark.asyncio
async def test_version_check_route_enforces_auth_and_bounds_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    check = MagicMock(side_effect=RuntimeError("upstream secret body"))
    monkeypatch.setattr("kohaku.webui.settings_routes.check_for_update", check)
    request = SimpleNamespace(path="/api/settings/version-check", headers=Headers())

    unauthorized = await _router(authorized=False).dispatch(None, request, request.path)
    assert unauthorized is not None
    assert unauthorized.status_code == 401
    check.assert_not_called()

    failed = await _router().dispatch(None, request, request.path)
    assert failed is not None
    assert failed.status_code == 500
    assert json.loads(failed.body) == {"error": "version check failed"}
    assert "upstream secret body" not in failed.body.decode()


@pytest.mark.parametrize("case", [
    "success", "unauthorized", "mutation-refusal", "refresh-refusal", "refresh-error",
    "refresh-cancel",
])
@pytest.mark.asyncio
async def test_gateway_refresh_notification_preserves_model_route_order_and_errors(
    monkeypatch, tmp_path: Path, case: str,
) -> None:
    from kohaku.cli.gateway_runtime import _webui_refresh_notification
    from kohaku.providers.unconfigured_provider import UnconfiguredProvider
    from kohaku.utils.llm_runtime import LLMRuntime
    from kohaku.webui.settings_contracts import WebUISettingsError

    runtime = LLMRuntime.capture(
        UnconfiguredProvider("test/model"), "test/model", context_window_tokens=4096,
    )
    error = (
        asyncio.CancelledError("synthetic cancellation") if case == "refresh-cancel"
        else RuntimeError("synthetic refresh failure") if case == "refresh-error"
        else WebUISettingsError("synthetic refusal", status=409)
    )
    seen: list[str] = []

    def mutate(query, *, config_path=None, rename_model_preset=None):
        assert query == {"name": ["test"], "new_name": ["next"]}
        assert config_path == tmp_path / "config.json"
        seen.append("mutate")
        if case == "mutation-refusal":
            raise error
        return {"updated": True}

    def refresh() -> LLMRuntime:
        assert seen == ["mutate"]
        seen.append("refresh")
        if case.startswith("refresh-"):
            raise error
        return runtime

    monkeypatch.setattr("kohaku.webui.settings_routes.update_model_configuration", mutate)
    notify = _webui_refresh_notification(refresh)
    path = "/api/settings/model-configurations/update"
    router = _router(
        config_path=tmp_path / "config.json", authorized=case != "unauthorized",
        refresh_runtime_config=notify,
    )
    request = _mutation_request(path, {"name": "test", "new_name": "next"})
    assert seen == []

    if case in {"refresh-error", "refresh-cancel"}:
        with pytest.raises(type(error)) as caught:
            await router.dispatch(None, request, path)
        assert caught.value is error
        assert seen == ["mutate", "refresh"]
    else:
        response = await router.dispatch(None, request, path)
        assert response is not None
        if case == "success":
            assert response.status_code == 200
            assert json.loads(response.body)["updated"] is True
            assert "test/model" not in response.body.decode()
            assert seen == ["mutate", "refresh"]
        elif case == "unauthorized":
            assert response.status_code == 401
            assert json.loads(response.body) == {"error": "Unauthorized"}
            assert seen == []
        else:
            assert response.status_code == 409
            assert json.loads(response.body) == {"error": "synthetic refusal"}
            assert seen == (["mutate"] if case == "mutation-refusal" else ["mutate", "refresh"])
