"""Home changes the active context and keeps authorized history available."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from kohaku.webui.home_history import home_request
from kohaku.webui.session_access import WebuiSessionAccess
from kohaku.webui.sidebar_state import read_webui_sidebar_state, write_webui_sidebar_state
from tests.agent.tools.test_sessions import _webui_request
from tests.webui.test_managed_display_origin import (
    KEY,
    _dispatch_one,
    _gateway,
    _submit,
)
from tests.webui.test_managed_display_origin import engine_config as engine_config
from tests.webui.test_managed_display_origin import isolate_projection as isolate_projection
from tests.webui.test_message_attempt_binding import _message_envelope


async def test_clear_keeps_history_out_of_the_next_prompt(engine_config, tmp_path, monkeypatch):
    monkeypatch.setattr("kohaku.agent.tools.sandbox.managed_bwrap_available", lambda: False)
    async with _gateway(engine_config, tmp_path, "PriorAnswer77", "Fresh") as (
        loop,
        channel,
        conn,
        provider,
    ):
        await _submit(channel, conn, "PriorQuestion77")
        await _dispatch_one(loop, channel)
        write_webui_sidebar_state({"home_session_key": KEY})
        sessions = loop.sessions
        start = home_request(sessions, "home.history", {})
        assert start["home_session_key"] == KEY
        clear = dict(
            operation_id="clear",
            revision=0,
            session_key=KEY,
            source=start["source"],
            model="model-a",
        )
        with pytest.raises(ValueError, match="home_busy"):
            home_request(sessions, "home.clear", clear, busy=True)
        assert home_request(sessions, "home.history", {}) == start

        a, b = await asyncio.gather(
            *(asyncio.to_thread(home_request, sessions, "home.clear", clear) for _ in range(2))
        )
        router = channel.gateway.http
        router.projects_mutations = SimpleNamespace(creation=None)
        replay = await router.dispatch_webui_mutation(conn, "home.clear", clear)
        assert replay.status_code == 200, replay.body
        assert a == b == json.loads(replay.body)
        page = home_request(sessions, "home.history", {})
        assert page["home_revision"] == 1 and page["home_session_key"] is None
        assert page["home_model"] == "model-a"
        assert [item["session_key"] for item in page["items"]] == [KEY]
        assert page["items"][0]["cleared_at"]
        assert len(provider.calls) == 1
        write_webui_sidebar_state({"home_session_key": KEY})
        assert read_webui_sidebar_state()["home_session_key"] is None
        with pytest.raises(ValueError, match="home_changed"):
            home_request(sessions, "home.clear", {**clear, "operation_id": "stale"})
        await _submit(channel, conn, "Delayed", turn_id="delayed")
        assert not loop.bus.inbound_size

        status, result = await router.mobile_api_payload("/api/webui/home/history", owner=True)
        assert status == 200 and result == page
        assert (await router.mobile_api_payload("/api/webui/home/history"))[0] == 403
        assert (await router.read_mobile_thread(KEY, {"view": ["history"]}, owner=False))[0] == 404
        status, thread = await router.read_mobile_thread(KEY, {"view": ["history"]}, owner=True)
        assert status == 200 and "PriorAnswer77" in str(thread["messages"])
        await channel._dispatch_envelope(conn, "owner", {"type": "new_chat"})
        current = router.home_candidates[conn]
        claim = dict(session_key=current, revision=0, operation_id="claim")
        with pytest.raises(ValueError, match="home_changed"):
            home_request(sessions, "home.claim", claim, issued_key=current)
        claimed = await router.dispatch_webui_mutation(conn, "home.claim", {**claim, "revision": 1})
        assert claimed.status_code == 200, claimed.body
        visible = router._sessions_list_payload()["sessions"]
        assert [s["key"] for s in visible] == [current]
        await channel._dispatch_envelope(
            conn,
            "owner",
            _message_envelope(
                chat_id=current.split(":", 1)[1],
                content="New topic",
                turn_id="second",
            ),
        )
        await _dispatch_one(loop, channel)
        assert len(provider.calls) == 2
        assert "PriorQuestion77" not in str(provider.calls[-1])
        assert "PriorAnswer77" not in str(provider.calls[-1])
        access = WebuiSessionAccess(sessions)
        assert not access.search("PriorAnswer77", 5, exclude_session_key="websocket:other")
        hits = access.search("PriorAnswer77", 5, exclude_session_key=current)
        assert [m["session_key"] for m in hits] == [KEY]
        reader = loop.tools.get("read_session")
        with _webui_request(current):
            result = json.loads(
                await reader.execute(session_key="home-history", query="PriorAnswer77")
            )
        assert result["results"][0]["session_ref"].startswith("#home-history/websocket%3A")
        assert "PriorAnswer77" in str(result["results"][0]["excerpts"])
        with _webui_request("websocket:other"):
            result = json.loads(
                await reader.execute(session_key="home-history", query="PriorAnswer77")
            )
        assert result["results"] == []
