"""MCP server cards: nothing is saved without the owner, and keys stay out of the model's view."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from kohaku.agent.tools.mcp import MCPProvider
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.config.loader import load_config, save_config
from kohaku.config.schema import Config, MCPServerConfig
from kohaku.webui.mcp_cards import CardError, McpChangeCards
from kohaku.webui.mcp_presets_api import MCP_PRESETS
from kohaku.webui.settings_services import WebUISettingsConfig

_SESSION = "websocket:home"


@pytest.fixture
def setup(tmp_path: Path):
    path = tmp_path / "config.json"
    save_config(Config(), path)
    provider = MCPProvider(
        {}, ToolRegistry(), server_loader=lambda: load_config(path).tools.mcp_servers
    )
    cards = McpChangeCards(provider, WebUISettingsConfig(path), AsyncMock(), lambda: _SESSION)
    return cards, path


async def _card(cards: McpChangeCards, action: str, args: dict):
    task = asyncio.create_task(cards.propose(action, _SESSION, args))
    for _ in range(100):
        if cards.pending() or task.done():
            break
        await asyncio.sleep(0.01)
    return task, cards.pending()[0]


def _reply(card: dict, approve: bool, **values: str) -> dict:
    return {
        "request_id": card["request_id"],
        "session_key": _SESSION,
        "approve": approve,
        "values": values,
    }


_ADD = {"name": "docs", "command": "no-such-program", "args": ["--serve"], "env_keys": ["TOKEN"]}


async def test_declined_card_saves_nothing(setup) -> None:
    cards, path = setup
    task, card = await _card(cards, "add", _ADD)
    assert card["command"] == ["no-such-program", "--serve"]
    assert cards.reply(_reply(card, False))
    assert (await task)["saved"] is False
    assert load_config(path).tools.mcp_servers == {}


async def test_approved_card_saves_once_and_returns_no_key(setup) -> None:
    cards, path = setup
    task, card = await _card(cards, "add", _ADD)
    with pytest.raises(ValueError):
        cards.reply(_reply(card, True))
    answer = _reply(card, True, **{"env:TOKEN": "sk-typed-in-card"})
    assert cards.reply(answer)
    assert not cards.reply(answer)  # a second device
    result = await task
    assert result == {"name": "docs", "saved": True, "reason": "program_not_found"}
    assert load_config(path).tools.mcp_servers["docs"].env == {"TOKEN": "sk-typed-in-card"}
    assert "sk-typed-in-card" not in json.dumps([result, card])


async def test_saved_key_does_not_follow_a_new_command(setup) -> None:
    cards, path = setup
    config = load_config(path)
    config.tools.mcp_servers["docs"] = MCPServerConfig(command="old", env={"TOKEN": "sk-old"})
    save_config(config, path)
    task, card = await _card(cards, "add", _ADD)
    assert card["replaces"] is True
    assert card["kept_keys"] == []
    assert card["fields"][0]["required"] is True
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cards.pending() == []


async def test_config_changed_while_card_open_saves_nothing(setup) -> None:
    cards, path = setup
    task, card = await _card(cards, "add", _ADD)
    config = load_config(path)
    config.tools.mcp_servers["docs"] = MCPServerConfig(command="other")
    save_config(config, path)
    cards.reply(_reply(card, True, **{"env:TOKEN": "x"}))
    with pytest.raises(CardError):
        await task
    assert load_config(path).tools.mcp_servers["docs"].command == "other"


@pytest.mark.parametrize(
    "args",
    [
        {"name": "a", "command": "x", "args": ["--api-key=sk-123"]},
        {"name": "a", "command": "x", "args": ["${OPENAI_API_KEY}"]},
        {"name": "a", "command": "x", "args": ["safe\u202etxt"]},
        {"name": "a", "url": "https://user:pw@example.com/mcp"},
        {"name": "a", "url": "http://127.0.0.1:8000/mcp"},
    ],
)
async def test_unsafe_proposals_never_become_cards(setup, args: dict) -> None:
    cards, _ = setup
    with pytest.raises(CardError):
        await cards.propose("add", _SESSION, args)
    assert cards.pending() == []


async def test_card_discloses_sign_in_that_saving_turns_on(setup, monkeypatch) -> None:
    cards, path = setup
    monkeypatch.setattr("kohaku.webui.mcp_cards.validate_url_target", lambda url, **kwargs: (True, ""))
    url = next(p.server.url for p in MCP_PRESETS if p.server and p.server.auth == "oauth")
    task, card = await _card(cards, "add", {"name": "mine", "url": url})
    assert card["oauth"] is True
    cards.reply(_reply(card, True))
    await task
    assert load_config(path).tools.mcp_servers["mine"].auth == "oauth"


async def test_remove_does_not_publish_saved_arguments_or_query(setup) -> None:
    cards, path = setup
    config = load_config(path)
    config.tools.mcp_servers = {
        "docs": MCPServerConfig(command="example", args=["--key", "private-value"]),
        "remote": MCPServerConfig(url="https://example.org/mcp?key=private-value"),
    }
    save_config(config, path)
    for name in ("docs", "remote"):
        task, card = await _card(cards, "remove", {"name": name})
        assert "private-value" not in json.dumps(card)
        assert not cards.reply({**_reply(card, True), "session_key": "websocket:other"})
        assert cards.reply(_reply(card, True))
        assert (await task)["saved"] is True
        assert name not in load_config(path).tools.mcp_servers


async def test_catalog_replacement_never_inherits_another_programs_key(setup, monkeypatch) -> None:
    cards, path = setup
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    monkeypatch.setattr(MCPProvider, "apply_server", AsyncMock(return_value=None))
    config = load_config(path)
    config.tools.mcp_servers["brave-search"] = MCPServerConfig(
        command="another-program", env={"BRAVE_API_KEY": "old-value"},
    )
    save_config(config, path)
    args = {"name": "brave-search"}
    task, card = await _card(cards, "change", args)
    assert card["catalog"] and card["replaces"] and not card["kept_keys"]
    with pytest.raises(ValueError):
        cards.reply(_reply(card, True))
    assert cards.reply(_reply(card, True, brave_api_key="new-value"))
    assert (await task)["saved"] is True
    saved = load_config(path).tools.mcp_servers["brave-search"]
    assert [saved.command, *saved.args] == card["command"]
    assert saved.env["BRAVE_API_KEY"] == "new-value"
    task, card = await _card(cards, "change", args)
    assert card["kept_keys"] and "new-value" not in json.dumps(card)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not cards.reply(_reply(card, True))


async def test_activation_refuses_a_different_saved_setup(monkeypatch) -> None:
    other = MCPServerConfig(command="changed-since-save")
    provider = MCPProvider({}, ToolRegistry(), server_loader=lambda: {"docs": other})
    connect = AsyncMock()
    monkeypatch.setattr("kohaku.agent.tools.mcp.connect_mcp_servers", connect)
    assert await provider.apply_server("docs", MCPServerConfig(command="approved")) == "unknown"
    assert provider.server_configs() == {}
    connect.assert_not_awaited()


async def test_changed_home_invalidates_an_open_card(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    save_config(Config(), path)
    home = _SESSION
    cards = McpChangeCards(
        MCPProvider({}, ToolRegistry()), WebUISettingsConfig(path), AsyncMock(), lambda: home,
    )
    task, card = await _card(cards, "add", _ADD)
    home = "websocket:new-home"
    assert not cards.reply(_reply(card, True, **{"env:TOKEN": "new-value"}))
    with pytest.raises(CardError, match="Home changed"):
        await task
    assert not load_config(path).tools.mcp_servers


async def home_proposal(setup, monkeypatch, **args):
    cards, _ = setup
    monkeypatch.setattr("kohaku.webui.mcp_cards.validate_url_target", lambda url, **kw: (True, ""))
    task = asyncio.create_task(cards.propose("add", _SESSION, args))
    try:
        while not cards.pending():
            if task.done():
                await task
            await asyncio.sleep(0)
        return cards.pending()[0]
    except CardError as exc:
        raise ValueError(str(exc)) from exc
    finally:
        if not task.done():
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["streamableHttp", "sse"])
async def test_custom_server_with_preset_name(setup, monkeypatch, transport):
    card = await home_proposal(setup, monkeypatch,
        name="supabase",
        url="https://example.org/mcp?mode=read",
        oauth=True,
        custom=True,
        transport=transport,
        query_params=["label=a&b"],
    )
    assert card["catalog"] is False
    assert card["url"] == "https://example.org/mcp?mode=read&label=a%26b"
    assert card["transport"] == transport


@pytest.mark.asyncio
async def test_reject_credential_parameter(setup, monkeypatch):
    with pytest.raises(ValueError) as error:
        await home_proposal(setup, monkeypatch,
            name="supabase",
            url="https://example.org/mcp?mode=read",
            oauth=True,
            custom=True,
            transport="streamableHttp",
            query_params=["access_token=test-secret"],
        )
    assert "test-secret" not in str(error.value)


@pytest.mark.asyncio
async def test_supabase_catalog_card_uses_hosted_oauth(setup) -> None:
    cards, _ = setup
    task, card = await _card(cards, "add", {"name": "supabase"})
    try:
        assert card["catalog"] is True
        assert card["oauth"] is True
        assert card["url"] == "https://mcp.supabase.com/mcp"
        assert card["transport"] == "streamableHttp"
        assert card["fields"] == []
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_supabase_custom_override_hint_and_oauth_inference(setup, monkeypatch) -> None:
    with pytest.raises(ValueError, match="custom=true"):
        await home_proposal(
            setup,
            monkeypatch,
            name="supabase",
            url="https://mcp.supabase.com/mcp?read_only=true",
        )

    card = await home_proposal(
        setup,
        monkeypatch,
        name="supabase",
        url="https://mcp.supabase.com/mcp?read_only=true",
        custom=True,
    )
    assert card["catalog"] is False
    assert card["oauth"] is True
    assert card["url"] == "https://mcp.supabase.com/mcp?read_only=true"
