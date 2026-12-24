"""Home sending to a Claude Code chat, idle and mid-turn.

Turns the owner starts, and Stop, are in tests/webui/test_direct_claude_sessions.py.

The gateway composition and the harness runner are real; only the SDK process is faked.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from kohaku.harness.backend import (
    ExternalSessionStarted,
    ExternalSteerAvailable,
    ExternalText,
    ExternalTurnFinished,
)
from kohaku.harness.claude_sdk import ClaudeSDKBackend
from tests.agent.test_dispatched_turn_steer import KEY, _dispatched_chat


class _FakeClaude:
    """One SDK process. A held prompt stays open until the test releases it."""

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.guidance: list[str] = []
        self.hold: str | None = None
        self.holding = asyncio.Event()
        self.signals: asyncio.Queue[str] = asyncio.Queue()

    async def run(self, request, _approve):
        yield ExternalSessionStarted("claude-session")
        self.prompts.append(request.prompt)
        if request.prompt == self.hold:
            self.holding.set()
            while await self.signals.get() == "guidance":
                yield ExternalSteerAvailable()
        yield ExternalText(f"Claude reply to {request.prompt}")
        yield ExternalTurnFinished()

    async def send_steer(self, prompt: str) -> bool:
        self.guidance.append(prompt)
        self.signals.put_nowait("finish")
        return True

    def notify_steer(self) -> None:
        self.signals.put_nowait("guidance")

    async def close(self) -> None:
        pass


@asynccontextmanager
async def _claude_chat(tmp_path, monkeypatch):
    claude = _FakeClaude()

    async def start(_backend, _request, *, resume, fork_session):
        return claude

    monkeypatch.setattr("kohaku.harness.claude_sdk.claude_sdk_available", lambda: True)
    monkeypatch.setattr(ClaudeSDKBackend, "start", start)

    def create_claude_chat(handle) -> None:
        handle.sessions.create_external_chat(KEY, {
            "project_path": str(handle.agent.workspace), "access_mode": "restricted",
        })

    async with _dispatched_chat(
        tmp_path, monkeypatch, [], prepare=create_claude_chat,
    ) as (handle, _provider, dispatch, send_now, user_messages):
        yield handle, claude, dispatch, send_now, user_messages
        # Only Claude answered; Kohaku's own model was never asked to.
        assert claude.prompts[0] == "Set up."


async def test_idle_claude_chat_takes_a_message_from_home(tmp_path, monkeypatch):
    async with _claude_chat(tmp_path, monkeypatch) as chat:
        _handle, claude, dispatch, _send_now, user_messages = chat
        result = await dispatch()

        assert result.error is None
        assert result.content == "Claude reply to Do the dispatched work."
        assert claude.prompts == ["Set up.", "Do the dispatched work."]
        assert user_messages() == ["Set up.", "Do the dispatched work."]


async def test_running_claude_turn_home_started_takes_a_message(tmp_path, monkeypatch):
    async with _claude_chat(tmp_path, monkeypatch) as chat:
        _handle, claude, dispatch, send_now, user_messages = chat
        claude.hold = "Do the dispatched work."
        turn = asyncio.create_task(dispatch())
        async with asyncio.timeout(5):
            await claude.holding.wait()
            assert await send_now("Also check Windows.")
            result = await turn

        assert result.error is None
        # Kohaku's usual context block travels with guidance, as it does on owner turns.
        assert len(claude.guidance) == 1
        assert claude.guidance[0].startswith("Also check Windows.")
        assert user_messages() == ["Set up.", "Do the dispatched work.", "Also check Windows."]
