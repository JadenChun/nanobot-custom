from __future__ import annotations

import base64
import json
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from kohaku.agent.tools.mcp_oauth import (
    MCPAuthorizationRequiredError,
    MCPOAuthHandlers,
    MCPOAuthStorage,
    create_mcp_oauth_auth,
    delete_mcp_oauth_credentials,
    mcp_oauth_has_credentials,
)
from kohaku.config.schema import MCPServerConfig


def _use_data_dir(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("kohaku.agent.tools.mcp_oauth.get_data_dir", lambda: tmp_path)


def test_mcp_server_config_accepts_explicit_oauth() -> None:
    config = MCPServerConfig.model_validate({
        "type": "streamableHttp",
        "url": "https://mcp.example.com/mcp",
        "auth": "oauth",
    })

    assert config.auth == "oauth"
    assert config.model_dump(by_alias=True)["auth"] == "oauth"


@pytest.mark.asyncio
async def test_mcp_oauth_storage_isolates_name_and_server_url(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)
    storage = MCPOAuthStorage("notion-work", "https://mcp.example.com/mcp")
    tokens = OAuthToken(access_token="access-secret", refresh_token="refresh-secret")
    client_info = OAuthClientInformationFull(
        redirect_uris=["https://agent.example/auth/mcp/callback"],
        client_id="client-id",
        client_secret="client-secret",
    )

    await storage.prepare_redirect_uri("https://agent.example/auth/mcp/callback")
    await storage.set_tokens(tokens)
    await storage.set_client_info(client_info)

    assert await storage.get_tokens() == tokens
    assert await storage.get_client_info() == client_info
    assert await storage.redirect_uri() == "https://agent.example/auth/mcp/callback"
    assert mcp_oauth_has_credentials("notion-work", "https://mcp.example.com/mcp")
    assert not mcp_oauth_has_credentials("notion-home", "https://mcp.example.com/mcp")
    assert not mcp_oauth_has_credentials("notion-work", "https://other.example.com/mcp")

    payload = json.loads((tmp_path / "auth" / "mcp.json").read_text(encoding="utf-8"))
    assert "https://mcp.example.com/mcp" not in str(payload)
    assert "access-secret" in str(payload)


@pytest.mark.asyncio
async def test_changed_redirect_uri_discards_dynamic_registration_but_keeps_tokens(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)
    storage = MCPOAuthStorage("linear", "https://mcp.linear.example/mcp")
    await storage.prepare_redirect_uri("https://old.example/auth/mcp/callback")
    await storage.set_tokens(OAuthToken(access_token="access-secret"))
    await storage.set_client_info(OAuthClientInformationFull(
        redirect_uris=["https://old.example/auth/mcp/callback"],
        client_id="old-client",
    ))

    await storage.prepare_redirect_uri("https://new.example/auth/mcp/callback")

    assert await storage.get_tokens() is not None
    assert await storage.get_client_info() is None


@pytest.mark.asyncio
async def test_reset_and_delete_credentials_are_scoped_to_one_server(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)
    first = MCPOAuthStorage("first", "https://mcp.example.com/mcp")
    second = MCPOAuthStorage("second", "https://mcp.example.com/mcp")
    await first.set_tokens(OAuthToken(access_token="first-token"))
    await second.set_tokens(OAuthToken(access_token="second-token"))

    await first.prepare_redirect_uri(
        "https://agent.example/auth/mcp/callback",
        reset=True,
    )

    assert await first.get_tokens() is None
    assert await second.get_tokens() is not None
    assert delete_mcp_oauth_credentials("first")
    assert not delete_mcp_oauth_credentials("first")
    assert await second.get_tokens() is not None


@pytest.mark.asyncio
async def test_deleted_credentials_reject_late_writes_from_stale_oauth_flow(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)
    server_url = "https://mcp.linear.example/mcp"
    stale = MCPOAuthStorage("linear", server_url)
    await stale.prepare_redirect_uri("https://old.example/auth/mcp/callback")

    assert delete_mcp_oauth_credentials("linear")
    await stale.set_tokens(OAuthToken(access_token="late-after-delete"))
    assert not mcp_oauth_has_credentials("linear", server_url)

    replacement = MCPOAuthStorage("linear", server_url)
    await replacement.prepare_redirect_uri("https://new.example/auth/mcp/callback")
    await stale.set_tokens(OAuthToken(access_token="late-after-replacement"))

    assert not mcp_oauth_has_credentials("linear", server_url)
    assert await replacement.get_tokens() is None

    await replacement.set_tokens(OAuthToken(access_token="fresh-token"))
    stored = await replacement.get_tokens()
    assert stored is not None
    assert stored.access_token == "fresh-token"


@pytest.mark.asyncio
async def test_delete_before_oauth_claim_rejects_late_credential_writes(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)
    server_url = "https://mcp.linear.example/mcp"
    stale = MCPOAuthStorage("linear", server_url)

    assert not delete_mcp_oauth_credentials("linear")
    with pytest.raises(MCPAuthorizationRequiredError, match="cancelled"):
        await stale.prepare_redirect_uri("https://old.example/auth/mcp/callback")
    await stale.set_tokens(OAuthToken(access_token="late-after-delete"))
    assert not mcp_oauth_has_credentials("linear", server_url)

    replacement = MCPOAuthStorage("linear", server_url)
    await replacement.prepare_redirect_uri("https://new.example/auth/mcp/callback")
    await replacement.set_tokens(OAuthToken(access_token="fresh-token"))
    assert mcp_oauth_has_credentials("linear", server_url)


@pytest.mark.asyncio
async def test_create_mcp_oauth_auth_uses_browser_handlers_and_persists_redirect(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)

    async def redirect(_url: str) -> None:
        return None

    async def callback() -> tuple[str, str | None]:
        return "code", "state"

    handlers = MCPOAuthHandlers(
        redirect_uri="https://agent.example/auth/mcp/callback",
        redirect_handler=redirect,
        callback_handler=callback,
    )

    auth = await create_mcp_oauth_auth(
        "xmind",
        "https://app.xmind.example/api/mcp",
        handlers,
    )

    assert str(auth.context.client_metadata.redirect_uris[0]) == (
        "https://agent.example/auth/mcp/callback"
    )
    assert str(auth.context.client_metadata.client_uri) == "https://github.com/HKUDS/nanobot"
    assert str(auth.context.client_metadata.logo_uri) == (
        "https://raw.githubusercontent.com/HKUDS/nanobot/main/"
        "webui/public/brand/nanobot_apple_touch.png"
    )
    assert auth.context.redirect_handler is redirect
    assert auth.context.callback_handler is callback
    storage = MCPOAuthStorage("xmind", "https://app.xmind.example/api/mcp")
    assert await storage.redirect_uri() == "https://agent.example/auth/mcp/callback"


@pytest.mark.asyncio
async def test_background_authorization_without_tokens_stops_locally(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)

    with pytest.raises(MCPAuthorizationRequiredError):
        await create_mcp_oauth_auth("notion", "https://mcp.notion.example/mcp")

    assert not (tmp_path / "auth" / "mcp.json").exists()


@pytest.mark.asyncio
async def test_background_authorization_request_clears_rejected_token(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)
    server_url = "https://mcp.example.com/mcp"
    storage = MCPOAuthStorage("notion", server_url)
    client_info = OAuthClientInformationFull(
        redirect_uris=["https://agent.example/auth/mcp/callback"],
        client_id="registered-client",
    )
    await storage.set_tokens(OAuthToken(access_token="rejected-token"))
    await storage.set_client_info(client_info)
    auth = await create_mcp_oauth_auth("notion", server_url)

    redirect_handler = auth.context.redirect_handler
    assert redirect_handler is not None
    with pytest.raises(MCPAuthorizationRequiredError):
        await redirect_handler("https://accounts.example.com/authorize?state=state")

    assert await storage.get_tokens() is None
    assert await storage.get_client_info() == client_info


@pytest.mark.asyncio
async def test_official_mcp_sdk_completes_discovery_registration_and_token_exchange(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)
    server_url = "https://mcp.example.com/mcp"
    authorization_url = ""
    requests: list[tuple[str, str]] = []

    async def redirect(url: str) -> None:
        nonlocal authorization_url
        authorization_url = url

    async def callback() -> tuple[str, str | None]:
        state = parse_qs(urlsplit(authorization_url).query)["state"][0]
        return "authorization-code", state

    auth = await create_mcp_oauth_auth(
        "company-mcp",
        server_url,
        MCPOAuthHandlers(
            redirect_uri="https://agent.example/auth/mcp/callback",
            redirect_handler=redirect,
            callback_handler=callback,
        ),
    )

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, str(request.url)))
        if str(request.url) == server_url:
            if request.headers.get("Authorization") == "Bearer access-token":
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(
                401,
                headers={
                    "WWW-Authenticate": (
                        'Bearer resource_metadata="https://mcp.example.com/'
                        '.well-known/oauth-protected-resource"'
                    )
                },
            )
        if request.url.path == "/.well-known/oauth-protected-resource":
            return httpx.Response(200, json={
                "resource": server_url,
                "authorization_servers": ["https://auth.example.com"],
            })
        if request.url.path == "/.well-known/oauth-authorization-server":
            return httpx.Response(200, json={
                "issuer": "https://auth.example.com",
                "authorization_endpoint": "https://auth.example.com/authorize",
                "token_endpoint": "https://auth.example.com/token",
                "registration_endpoint": "https://auth.example.com/register",
                "response_types_supported": ["code"],
                "code_challenge_methods_supported": ["S256"],
            })
        if request.url.path == "/register":
            registration = json.loads(request.content)
            assert registration["client_uri"] == "https://github.com/HKUDS/nanobot"
            assert registration["logo_uri"].endswith(
                "/webui/public/brand/nanobot_apple_touch.png"
            )
            return httpx.Response(201, json={
                "client_id": "nanobot-client",
                "redirect_uris": ["https://agent.example/auth/mcp/callback"],
                "token_endpoint_auth_method": "none",
            })
        if request.url.path == "/token":
            return httpx.Response(200, json={
                "access_token": "access-token",
                "refresh_token": "refresh-token",
                "token_type": "Bearer",
                "expires_in": 3600,
            })
        return httpx.Response(404)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond),
        auth=auth,
    ) as client:
        response = await client.get(server_url)

    assert response.status_code == 200
    assert urlsplit(authorization_url)._replace(query="").geturl() == (
        "https://auth.example.com/authorize"
    )
    assert ("POST", "https://auth.example.com/register") in requests
    assert ("POST", "https://auth.example.com/token") in requests
    stored = await MCPOAuthStorage("company-mcp", server_url).get_tokens()
    assert stored is not None
    assert stored.access_token == "access-token"
    assert stored.refresh_token == "refresh-token"


def _basic_header(client_id: str, client_secret: str) -> str:
    raw = f"{client_id}:{client_secret}".encode()
    return f"Basic {base64.b64encode(raw).decode()}"


@pytest.mark.asyncio
async def test_confidential_dcr_omitting_auth_method_uses_basic_auth(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)
    server_url = "https://mcp.example.com/mcp"
    authorization_url = ""
    dcr_methods: list[str | None] = []
    token_auth_headers: list[str | None] = []

    async def redirect(url: str) -> None:
        nonlocal authorization_url
        authorization_url = url

    async def callback() -> tuple[str, str | None]:
        state = parse_qs(urlsplit(authorization_url).query)["state"][0]
        return "auth-code", state

    auth = await create_mcp_oauth_auth(
        "supabase-like",
        server_url,
        MCPOAuthHandlers(
            redirect_uri="http://127.0.0.1:8767/auth/mcp/callback",
            redirect_handler=redirect,
            callback_handler=callback,
        ),
    )

    async def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == server_url:
            if request.headers.get("Authorization") == "Bearer sb-access":
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(
                401,
                headers={
                    "WWW-Authenticate": (
                        'Bearer resource_metadata="https://mcp.example.com/'
                        '.well-known/oauth-protected-resource/mcp"'
                    )
                },
            )
        if request.url.path == "/.well-known/oauth-protected-resource/mcp":
            return httpx.Response(200, json={
                "resource": server_url,
                "authorization_servers": ["https://auth.example.com"],
            })
        if request.url.path == "/.well-known/oauth-authorization-server":
            return httpx.Response(200, json={
                "issuer": "https://auth.example.com",
                "authorization_endpoint": "https://auth.example.com/v1/oauth/authorize",
                "token_endpoint": "https://auth.example.com/v1/oauth/token",
                "registration_endpoint": "https://auth.example.com/platform/oauth/apps/register",
                "response_types_supported": ["code"],
                "token_endpoint_auth_methods_supported": [
                    "client_secret_basic",
                    "client_secret_post",
                ],
                "code_challenge_methods_supported": ["S256"],
            })
        if request.url.path == "/platform/oauth/apps/register":
            registration = json.loads(request.content)
            dcr_methods.append(registration.get("token_endpoint_auth_method"))
            return httpx.Response(201, json={
                "client_id": "conf-id",
                "client_secret": "conf-secret",
                "redirect_uris": ["http://127.0.0.1:8767/auth/mcp/callback"],
            })
        if request.url.path == "/v1/oauth/token":
            token_auth_headers.append(request.headers.get("Authorization"))
            if request.headers.get("Authorization") != _basic_header("conf-id", "conf-secret"):
                return httpx.Response(422, json={"message": "Required parameter: client_secret"})
            return httpx.Response(200, json={
                "access_token": "sb-access",
                "refresh_token": "sb-refresh",
                "token_type": "Bearer",
                "expires_in": 3600,
            })
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), auth=auth) as client:
        response = await client.get(server_url)

    assert response.status_code == 200
    assert dcr_methods == ["client_secret_basic"]
    assert token_auth_headers == [_basic_header("conf-id", "conf-secret")]
    stored = await MCPOAuthStorage("supabase-like", server_url).get_tokens()
    assert stored is not None
    assert stored.access_token == "sb-access"
    assert stored.refresh_token == "sb-refresh"


@pytest.mark.asyncio
async def test_precached_confidential_client_without_auth_method_uses_basic_auth(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)
    server_url = "https://mcp.example.com/mcp"
    storage = MCPOAuthStorage("cached-supabase", server_url)
    await storage.prepare_redirect_uri("http://127.0.0.1:8767/auth/mcp/callback")
    await storage.set_client_info(OAuthClientInformationFull(
        client_id="cached-id",
        client_secret="cached-secret",
        redirect_uris=["http://127.0.0.1:8767/auth/mcp/callback"],
        issuer="https://auth.example.com/",
    ))
    authorization_url = ""
    dcr_called = False
    token_auth_headers: list[str | None] = []

    async def redirect(url: str) -> None:
        nonlocal authorization_url
        authorization_url = url

    async def callback() -> tuple[str, str | None]:
        state = parse_qs(urlsplit(authorization_url).query)["state"][0]
        return "auth-code", state

    auth = await create_mcp_oauth_auth(
        "cached-supabase",
        server_url,
        MCPOAuthHandlers(
            redirect_uri="http://127.0.0.1:8767/auth/mcp/callback",
            redirect_handler=redirect,
            callback_handler=callback,
        ),
    )

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal dcr_called
        if str(request.url) == server_url:
            if request.headers.get("Authorization") == "Bearer cached-access":
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(401)
        if request.url.path == "/.well-known/oauth-protected-resource/mcp":
            return httpx.Response(200, json={
                "resource": server_url,
                "authorization_servers": ["https://auth.example.com"],
            })
        if request.url.path == "/.well-known/oauth-authorization-server":
            return httpx.Response(200, json={
                "issuer": "https://auth.example.com",
                "authorization_endpoint": "https://auth.example.com/v1/oauth/authorize",
                "token_endpoint": "https://auth.example.com/v1/oauth/token",
                "registration_endpoint": "https://auth.example.com/register",
                "response_types_supported": ["code"],
                "token_endpoint_auth_methods_supported": [
                    "client_secret_basic",
                    "client_secret_post",
                ],
            })
        if request.url.path == "/register":
            dcr_called = True
            return httpx.Response(500)
        if request.url.path == "/v1/oauth/token":
            token_auth_headers.append(request.headers.get("Authorization"))
            if request.headers.get("Authorization") != _basic_header("cached-id", "cached-secret"):
                return httpx.Response(422, json={"message": "Required parameter: client_secret"})
            return httpx.Response(200, json={
                "access_token": "cached-access",
                "token_type": "Bearer",
            })
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), auth=auth) as client:
        response = await client.get(server_url)

    assert response.status_code == 200
    assert dcr_called is False
    assert token_auth_headers == [_basic_header("cached-id", "cached-secret")]
    stored = await MCPOAuthStorage("cached-supabase", server_url).get_tokens()
    assert stored is not None
    assert stored.access_token == "cached-access"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("supported_methods", "expected_method", "returns_secret", "expects_basic", "expects_body"),
    [
        (["client_secret_post"], "client_secret_post", True, False, True),
        (["none"], "none", False, False, False),
    ],
)
async def test_dcr_and_token_auth_follow_server_supported_methods(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    supported_methods: list[str],
    expected_method: str,
    returns_secret: bool,
    expects_basic: bool,
    expects_body: bool,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)
    server_url = "https://mcp.example.com/mcp"
    authorization_url = ""
    dcr_methods: list[str | None] = []
    seen_token_header: str | None = None
    seen_token_body: dict[str, list[str]] = {}

    async def redirect(url: str) -> None:
        nonlocal authorization_url
        authorization_url = url

    async def callback() -> tuple[str, str | None]:
        state = parse_qs(urlsplit(authorization_url).query)["state"][0]
        return "auth-code", state

    auth = await create_mcp_oauth_auth(
        f"srv-{expected_method}",
        server_url,
        MCPOAuthHandlers(
            redirect_uri="http://127.0.0.1:8767/auth/mcp/callback",
            redirect_handler=redirect,
            callback_handler=callback,
        ),
    )

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal seen_token_header, seen_token_body
        if str(request.url) == server_url:
            if request.headers.get("Authorization") == "Bearer tok":
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(401)
        if request.url.path == "/.well-known/oauth-protected-resource/mcp":
            return httpx.Response(200, json={
                "resource": server_url,
                "authorization_servers": ["https://auth.example.com"],
            })
        if request.url.path == "/.well-known/oauth-authorization-server":
            return httpx.Response(200, json={
                "issuer": "https://auth.example.com",
                "authorization_endpoint": "https://auth.example.com/authorize",
                "token_endpoint": "https://auth.example.com/token",
                "registration_endpoint": "https://auth.example.com/register",
                "response_types_supported": ["code"],
                "token_endpoint_auth_methods_supported": supported_methods,
            })
        if request.url.path == "/register":
            registration = json.loads(request.content)
            dcr_methods.append(registration.get("token_endpoint_auth_method"))
            payload: dict[str, object] = {
                "client_id": "cid",
                "redirect_uris": ["http://127.0.0.1:8767/auth/mcp/callback"],
            }
            if returns_secret:
                payload["client_secret"] = "csecret"
            return httpx.Response(201, json=payload)
        if request.url.path == "/token":
            seen_token_header = request.headers.get("Authorization")
            seen_token_body = parse_qs(request.content.decode())
            return httpx.Response(200, json={"access_token": "tok", "token_type": "Bearer"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), auth=auth) as client:
        response = await client.get(server_url)

    assert response.status_code == 200
    assert dcr_methods == [expected_method]
    assert (seen_token_header is not None) is expects_basic
    assert ("client_secret" in seen_token_body) is expects_body
    if expects_body:
        assert seen_token_body["client_secret"] == ["csecret"]


@pytest.mark.asyncio
async def test_background_401_refreshes_against_discovered_token_endpoint_and_keeps_refresh_token(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)
    server_url = "https://mcp.example.com/mcp"
    storage = MCPOAuthStorage("remote-srv", server_url)
    await storage.prepare_redirect_uri("http://127.0.0.1:8767/auth/mcp/callback")
    await storage.set_client_info(OAuthClientInformationFull(
        client_id="cid",
        client_secret="csecret",
        redirect_uris=["http://127.0.0.1:8767/auth/mcp/callback"],
        issuer="https://auth.example.com/",
    ))
    await storage.set_tokens(OAuthToken(
        access_token="expired-token",
        refresh_token="refresh-1",
    ))
    auth = await create_mcp_oauth_auth("remote-srv", server_url)
    token_requests: list[tuple[str, str | None, dict[str, list[str]]]] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == server_url:
            if request.headers.get("Authorization") == "Bearer fresh-token":
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(
                401,
                headers={
                    "WWW-Authenticate": (
                        'Bearer resource_metadata="https://mcp.example.com/'
                        '.well-known/oauth-protected-resource/mcp"'
                    )
                },
            )
        if request.url.path == "/.well-known/oauth-protected-resource/mcp":
            return httpx.Response(200, json={
                "resource": server_url,
                "authorization_servers": ["https://auth.example.com"],
            })
        if request.url.path == "/.well-known/oauth-authorization-server":
            return httpx.Response(200, json={
                "issuer": "https://auth.example.com",
                "authorization_endpoint": "https://auth.example.com/v1/oauth/authorize",
                "token_endpoint": "https://auth.example.com/v1/oauth/token",
                "response_types_supported": ["code"],
                "token_endpoint_auth_methods_supported": ["client_secret_basic"],
            })
        if request.url.path == "/v1/oauth/token":
            body = parse_qs(request.content.decode())
            token_requests.append((str(request.url), request.headers.get("Authorization"), body))
            assert body["grant_type"] == ["refresh_token"]
            assert body["refresh_token"] == ["refresh-1"]
            assert request.headers.get("Authorization") == _basic_header("cid", "csecret")
            return httpx.Response(200, json={
                "access_token": "fresh-token",
                "token_type": "Bearer",
                "expires_in": 3600,
            })
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), auth=auth) as client:
        response = await client.get(server_url)

    assert response.status_code == 200
    assert len(token_requests) == 1
    assert token_requests[0][0] == "https://auth.example.com/v1/oauth/token"
    stored = await storage.get_tokens()
    assert stored is not None
    assert stored.access_token == "fresh-token"
    assert stored.refresh_token == "refresh-1"


@pytest.mark.asyncio
async def test_background_401_refresh_failure_clears_tokens_but_keeps_client_info(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)
    server_url = "https://mcp.example.com/mcp"
    storage = MCPOAuthStorage("revoked-srv", server_url)
    client_info = OAuthClientInformationFull(
        client_id="cid",
        client_secret="csecret",
        redirect_uris=["http://127.0.0.1:8767/auth/mcp/callback"],
        issuer="https://auth.example.com/",
    )
    await storage.prepare_redirect_uri("http://127.0.0.1:8767/auth/mcp/callback")
    await storage.set_client_info(client_info)
    await storage.set_tokens(OAuthToken(
        access_token="expired-token",
        refresh_token="revoked-refresh",
    ))
    auth = await create_mcp_oauth_auth("revoked-srv", server_url)

    async def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == server_url:
            return httpx.Response(401)
        if request.url.path == "/.well-known/oauth-protected-resource/mcp":
            return httpx.Response(200, json={
                "resource": server_url,
                "authorization_servers": ["https://auth.example.com"],
            })
        if request.url.path == "/.well-known/oauth-authorization-server":
            return httpx.Response(200, json={
                "issuer": "https://auth.example.com",
                "authorization_endpoint": "https://auth.example.com/v1/oauth/authorize",
                "token_endpoint": "https://auth.example.com/v1/oauth/token",
                "response_types_supported": ["code"],
            })
        if request.url.path == "/v1/oauth/token":
            return httpx.Response(400, json={"error": "invalid_grant"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), auth=auth) as client:
        with pytest.raises(MCPAuthorizationRequiredError):
            await client.get(server_url)

    assert await storage.get_tokens() is None
    assert await storage.get_client_info() == client_info


@pytest.mark.asyncio
async def test_background_403_insufficient_scope_does_not_attempt_refresh(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_data_dir(tmp_path, monkeypatch)
    server_url = "https://mcp.example.com/mcp"
    storage = MCPOAuthStorage("scope-srv", server_url)
    await storage.prepare_redirect_uri("http://127.0.0.1:8767/auth/mcp/callback")
    await storage.set_client_info(OAuthClientInformationFull(
        client_id="cid",
        client_secret="csecret",
        redirect_uris=["http://127.0.0.1:8767/auth/mcp/callback"],
        issuer="https://auth.example.com/",
    ))
    await storage.set_tokens(OAuthToken(
        access_token="read-token",
        refresh_token="refresh-1",
    ))
    auth = await create_mcp_oauth_auth("scope-srv", server_url)
    token_called = False

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal token_called
        if str(request.url) == server_url:
            return httpx.Response(
                403,
                headers={"WWW-Authenticate": 'Bearer error="insufficient_scope", scope="write"'},
            )
        if request.url.path == "/.well-known/oauth-protected-resource/mcp":
            return httpx.Response(200, json={
                "resource": server_url,
                "authorization_servers": ["https://auth.example.com"],
            })
        if request.url.path == "/.well-known/oauth-authorization-server":
            return httpx.Response(200, json={
                "issuer": "https://auth.example.com",
                "authorization_endpoint": "https://auth.example.com/v1/oauth/authorize",
                "token_endpoint": "https://auth.example.com/v1/oauth/token",
                "response_types_supported": ["code"],
            })
        if request.url.path == "/v1/oauth/token":
            token_called = True
            return httpx.Response(200, json={"access_token": "should-not-happen"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond), auth=auth) as client:
        with pytest.raises(MCPAuthorizationRequiredError):
            await client.get(server_url)

    assert token_called is False
    assert await storage.get_tokens() is None
