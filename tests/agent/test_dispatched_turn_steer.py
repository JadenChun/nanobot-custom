"""A turn that Home dispatched takes guidance like a turn the owner sent."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager

from kohaku.agent.turn import TurnRequest, TurnSource
from kohaku.bus.events import InboundMessage
from kohaku.bus.runtime_events import TurnCompleted
from kohaku.providers.base import LLMResponse
from kohaku.security.workspace_access import (
    WORKSPACE_SCOPE_METADATA_KEY,
    current_workspace_focus,
)
from tests.migration.test_local_runtime_activation import (
    _config,
    _running_composition,
    _ScriptedProvider,
)

CHAT = "dispatched"
KEY = f"websocket:{CHAT}"
TURN = "dispatched-turn"


class _HookedProvider(_ScriptedProvider):
    """Run a callback while a chosen request is in flight."""

    def __init__(self, answers: list[str]) -> None:
        super().__init__([LLMResponse(content=text) for text in answers])
        self.hooks: dict[int, Callable[[], Awaitable[None]]] = {}

    async def chat(self, messages, tools=None, model=None, **kwargs):
        if hook := self.hooks.pop(len(self.requests) + 1, None):
            await hook()
        return await super().chat(messages, tools, model, **kwargs)


@asynccontextmanager
async def _dispatched_chat(tmp_path, monkeypatch, answers, *, prepare=None):
    """A chat with one finished turn, plus a way to dispatch the next one."""
    config = _config(tmp_path)
    provider = _HookedProvider(["Ready.", *answers])
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        completions: list[TurnCompleted] = []
        handle.bus.subscribe(completions.append, TurnCompleted)
        if prepare:
            prepare(handle)
        await handle.bus.publish_inbound(InboundMessage(
            channel="websocket", sender_id="webui", chat_id=CHAT, content="Set up.",
            metadata={"webui": True, "webui_turn_id": "setup"},
        ))
        async with asyncio.timeout(5):
            while not completions or handle.agent.run_control.active_run(KEY):
                await asyncio.sleep(0.01)

        def saved():
            return handle.sessions.source_backend(KEY).source.load_source_snapshot(KEY)

        async def dispatch():
            snapshot = saved()
            async with asyncio.timeout(10):
                return await handle.agent.execute_turn(
                    TurnRequest(
                        content="Do the dispatched work.",
                        session_key=KEY,
                        source=TurnSource.GATEWAY,
                        expected_source_state=snapshot.state,
                        metadata={"webui": True, "webui_turn_id": TURN},
                    ),
                    routed_turn=True,
                    routed_event_count=len(snapshot.events),
                )

        async def send_now(text: str) -> bool:
            run = handle.agent.run_control.active_run(KEY)
            if run is None:
                return False
            message = InboundMessage(
                channel="websocket", sender_id="webui", chat_id=CHAT, content=text,
                metadata={"webui": True},
            )
            return await handle.agent.run_control.enqueue_steer(KEY, message, turn_id=TURN)

        def user_messages() -> list[str]:
            return [e["content"] for e in saved().events if e.get("role") == "user"]

        yield handle, provider, dispatch, send_now, user_messages


async def test_dispatched_turn_takes_a_message_while_it_runs(tmp_path, monkeypatch):
    async with _dispatched_chat(tmp_path, monkeypatch, ["Working.", "Done."]) as chat:
        handle, provider, dispatch, send_now, user_messages = chat
        accepted: list[bool] = []
        can_steer: list[bool] = []

        async def while_running() -> None:
            can_steer.append(handle.agent.run_control.snapshot(KEY)["can_steer"])
            accepted.append(await send_now("Also check Windows."))

        provider.hooks[2] = while_running
        result = await dispatch()

        assert result.content == "Done."
        assert can_steer == [True] and accepted == [True]
        assert user_messages() == ["Set up.", "Do the dispatched work.", "Also check Windows."]
        assert "Also check Windows." in str(provider.requests[-1])


async def test_message_sent_as_soon_as_the_turn_offers_it(tmp_path, monkeypatch):
    async with _dispatched_chat(tmp_path, monkeypatch, ["Working.", "Done."]) as chat:
        handle, _provider, dispatch, send_now, user_messages = chat
        publish = handle.agent._publish_run_state_for_key
        accepted: list[bool] = []

        async def publish_then_send(key: str) -> None:
            await publish(key)
            # The first publication is the one that offers "Send now".
            if not accepted and handle.agent.run_control.active_run(key):
                accepted.append(await send_now("Right away."))

        monkeypatch.setattr(handle.agent, "_publish_run_state_for_key", publish_then_send)
        result = await dispatch()

        assert accepted == [True]
        assert result.error is None
        assert user_messages().count("Right away.") == 1
        assert user_messages().count("Do the dispatched work.") == 1


async def test_message_as_the_turn_ends_is_refused_and_not_saved(tmp_path, monkeypatch):
    async with _dispatched_chat(tmp_path, monkeypatch, ["Done."]) as chat:
        handle, provider, dispatch, send_now, user_messages = chat
        accepted: list[bool] = []

        async def too_late(_event: TurnCompleted) -> None:
            # The answer is final but the run is still registered.
            assert handle.agent.run_control.active_run(KEY) is not None
            accepted.append(await send_now("Too late."))

        handle.bus.subscribe(too_late, TurnCompleted)
        await dispatch()

        assert accepted == [False]
        assert "Too late." not in user_messages()
        assert len(provider.requests) == 2


async def test_message_with_different_access_is_refused(tmp_path, monkeypatch):
    async with _dispatched_chat(tmp_path, monkeypatch, ["Done."]) as chat:
        handle, provider, dispatch, _send_now, user_messages = chat
        accepted: list[bool] = []

        async def while_running() -> None:
            run = handle.agent.run_control.active_run(KEY)
            assert run is not None and run.workspace_scope is not None
            message = InboundMessage(
                channel="websocket", sender_id="webui", chat_id=CHAT, content="Use full access.",
                metadata={WORKSPACE_SCOPE_METADATA_KEY: {
                    **run.workspace_scope, "access_mode": "full",
                }},
            )
            accepted.append(
                await handle.agent.run_control.enqueue_steer(KEY, message, turn_id=TURN)
            )

        await handle.bus.publish_inbound(InboundMessage(
            channel="websocket", sender_id="webui", chat_id=CHAT, content="Save the access.",
            metadata={"webui": True, "webui_turn_id": "scoped", WORKSPACE_SCOPE_METADATA_KEY: {
                "project_path": str(handle.agent.workspace), "access_mode": "restricted",
            }},
        ))
        async with asyncio.timeout(5):
            while len(provider.requests) < 2 or handle.agent.run_control.active_run(KEY):
                await asyncio.sleep(0.01)
        provider.responses.append(LLMResponse(content="Finished."))
        provider.hooks[3] = while_running
        await dispatch()

        assert accepted == [False]
        assert "Use full access." not in user_messages()


async def test_message_accepted_by_a_failing_turn_is_answered_afterwards(tmp_path, monkeypatch):
    async with _dispatched_chat(tmp_path, monkeypatch, ["Answered."]) as chat:
        handle, provider, dispatch, send_now, user_messages = chat
        accepted: list[bool] = []

        async def send_then_fail() -> None:
            accepted.append(await send_now("Do not lose this."))
            raise RuntimeError("provider failed")

        provider.hooks[2] = send_then_fail
        await dispatch()
        async with asyncio.timeout(5):
            while (
                "Do not lose this." not in user_messages()
                or handle.agent.run_control.active_run(KEY)
            ):
                await asyncio.sleep(0.01)

        assert accepted == [True]
        assert user_messages().count("Do not lose this.") == 1


async def test_full_access_message_without_a_grant_leaves_an_unsaved_chat_in_sandbox(
    tmp_path, monkeypatch,
):
    async with _dispatched_chat(tmp_path, monkeypatch, ["Working.", "Done."]) as chat:
        handle, provider, dispatch, _send_now, user_messages = chat
        access: list[str] = []

        def record_access() -> None:
            focus = current_workspace_focus()
            assert focus is not None
            access.append(focus.scope.access_mode)

        async def while_running() -> None:
            run = handle.agent.run_control.active_run(KEY)
            # Nothing is saved for this chat, so there is no access to compare with.
            assert run is not None and run.workspace_scope is None
            record_access()
            await handle.agent.run_control.enqueue_steer(KEY, InboundMessage(
                channel="websocket", sender_id="webui", chat_id=CHAT, content="Use full access.",
                metadata={"webui": True, WORKSPACE_SCOPE_METADATA_KEY: {
                    "project_path": str(handle.agent.workspace), "access_mode": "full",
                }},
            ), turn_id=TURN)

        async def after_message() -> None:
            record_access()

        provider.hooks[2] = while_running
        provider.hooks[3] = after_message
        await dispatch()

        assert "Use full access." in user_messages()
        assert access == ["restricted", "restricted"]
