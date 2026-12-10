"""AI clean-up of voice transcripts: never loses the original text."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from kohaku.audio.transcript_correction import correct_transcript


class FakeProvider:
    def __init__(self, reply: str = "", *, finish_reason: str = "stop", delay: float = 0.0) -> None:
        self.reply = reply
        self.finish_reason = finish_reason
        self.delay = delay
        self.calls: list[dict[str, Any]] = []

    async def chat_with_retry(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        self.calls.append({"messages": messages, **kwargs})
        if self.delay:
            await asyncio.sleep(self.delay)
        return SimpleNamespace(content=self.reply, finish_reason=self.finish_reason)


def _loader(provider: FakeProvider, seen: list[Path | None] | None = None) -> Any:
    def load(config_path: Path | None) -> Any:
        if seen is not None:
            seen.append(config_path)
        return SimpleNamespace(provider=provider, model="test-model")

    return load


async def test_returns_corrected_text_from_default_model(tmp_path: Path) -> None:
    provider = FakeProvider('"Please book a table for two at seven."')
    seen: list[Path | None] = []
    config_path = tmp_path / "config.json"

    text = await correct_transcript(
        "please book a table for to at seven",
        config_path=config_path,
        snapshot_loader=_loader(provider, seen),
    )

    assert text == "Please book a table for two at seven."
    assert seen == [config_path]
    call = provider.calls[0]
    assert call["model"] == "test-model"
    assert call["tools"] is None
    assert call["temperature"] == 0.0
    assert call["messages"][1]["content"] == (
        "<transcript>please book a table for to at seven</transcript>"
    )


async def test_keeps_original_when_reply_is_implausible() -> None:
    original = "turn on the lights"
    rambling = FakeProvider("Sure! Here is a long explanation of how lights work. " * 5)
    assert await correct_transcript(
        original, config_path=None, snapshot_loader=_loader(rambling)
    ) == original

    empty = FakeProvider("")
    assert await correct_transcript(original, config_path=None, snapshot_loader=_loader(empty)) == original

    errored = FakeProvider("Turn on the lights.", finish_reason="error")
    assert await correct_transcript(
        original, config_path=None, snapshot_loader=_loader(errored)
    ) == original


async def test_keeps_original_on_failure_or_timeout() -> None:
    def broken(_config_path: Path | None) -> Any:
        raise RuntimeError("no provider configured")

    assert await correct_transcript("hello", config_path=None, snapshot_loader=broken) == "hello"

    slow = FakeProvider("Hello.", delay=1.0)
    assert await correct_transcript(
        "hello", config_path=None, timeout_s=0.05, snapshot_loader=_loader(slow)
    ) == "hello"


async def test_skips_empty_and_overlong_text() -> None:
    provider = FakeProvider("x")
    assert await correct_transcript("  ", config_path=None, snapshot_loader=_loader(provider)) == "  "
    long_text = "word " * 1_000
    assert await correct_transcript(
        long_text, config_path=None, snapshot_loader=_loader(provider)
    ) == long_text
    assert provider.calls == []
