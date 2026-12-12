"""Live transcription frames (``transcribe_stream``) on the WebUI socket."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import Any

import pytest

from kohaku.audio.live_stt import LiveSTTError
from kohaku.config.loader import save_config
from kohaku.config.schema import Config
from kohaku.webui.transcription_stream_ws import LiveTranscriptionWire


class FakeSession:
    instances: list[FakeSession] = []

    def __init__(self, options: Any, *, language: str | None, max_seconds: float, on_partial: Any) -> None:
        self.options = options
        self.language = language
        self.max_seconds = max_seconds
        self.on_partial = on_partial
        self.audio = bytearray()
        self.cancelled = False
        self.final = "raw words"
        FakeSession.instances.append(self)

    def append(self, pcm: bytes) -> None:
        if len(pcm) % 2:
            raise LiveSTTError("invalid_audio")
        self.audio += pcm

    async def finish(self) -> str:
        await self.on_partial("raw")
        return self.final

    async def cancel(self) -> None:
        self.cancelled = True


class Harness:
    def __init__(self, config_path: Path, corrected: list[str]) -> None:
        self.events: list[tuple[str, dict[str, Any]]] = []
        self.corrected = corrected

        async def send(_connection: Any, event: str, fields: dict[str, Any]) -> None:
            self.events.append((event, fields))

        async def corrector(text: str, path: Path | None) -> str:
            assert path == config_path
            self.corrected.append(text)
            return text.upper()

        self.wire = LiveTranscriptionWire(
            send,
            config_path=lambda: config_path,
            session_factory=FakeSession,
            corrector=corrector,
        )

    async def frame(self, action: str, request_id: str = "live-1", **extra: Any) -> None:
        await self.wire.handle("conn", {"type": "transcribe_stream", "action": action, "request_id": request_id, **extra})

    async def settle(self) -> None:
        for _ in range(5):
            await asyncio.sleep(0)


@pytest.fixture
def make_harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    FakeSession.instances = []
    monkeypatch.setattr("kohaku.audio.transcription.runtime_installed", lambda: True)

    def make(*, provider: str = "local", correct_text: bool = False, language: str | None = "en") -> Harness:
        config = Config()
        config.transcription.provider = provider
        config.transcription.language = language
        config.transcription.correct_text = correct_text
        path = tmp_path / f"config-{provider}-{correct_text}.json"
        save_config(config, path)
        return Harness(path, [])

    return make


def _pcm(size: int = 640) -> str:
    return base64.b64encode(b"\x01\x00" * (size // 2)).decode("ascii")


async def test_stream_lifecycle_returns_final_text(make_harness: Any) -> None:
    harness = make_harness()
    await harness.frame("start")
    await harness.frame("chunk", pcm=_pcm())
    await harness.frame("stop")
    await harness.settle()

    session = FakeSession.instances[0]
    assert session.language == "en"
    assert session.max_seconds == 120.0
    assert bytes(session.audio) == b"\x01\x00" * 320
    assert harness.events == [
        ("transcription_stream_ready", {"request_id": "live-1"}),
        ("transcription_partial", {"request_id": "live-1", "text": "raw"}),
        ("transcription_result", {"request_id": "live-1", "text": "raw words"}),
    ]
    assert harness.corrected == []
    assert harness.wire.active_sessions("conn") == 0


async def test_stream_runs_ai_correction_when_enabled(make_harness: Any) -> None:
    harness = make_harness(correct_text=True)
    await harness.frame("start")
    await harness.frame("stop")
    await harness.settle()

    assert harness.corrected == ["raw words"]
    assert harness.events[-1] == ("transcription_result", {"request_id": "live-1", "text": "RAW WORDS"})


async def test_cloud_provider_answers_live_unsupported(make_harness: Any) -> None:
    harness = make_harness(provider="groq")
    await harness.frame("start")
    assert harness.events == [
        ("transcription_error", {"request_id": "live-1", "detail": "live_unsupported", "provider": "groq"}),
    ]
    assert FakeSession.instances == []


async def test_local_engine_must_be_installed(make_harness: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("kohaku.audio.transcription.runtime_installed", lambda: False)
    harness = make_harness()
    await harness.frame("start")
    assert harness.events[0][1]["detail"] == "not_configured"


async def test_rejects_bad_frames_and_drops_broken_streams(make_harness: Any) -> None:
    harness = make_harness()
    await harness.wire.handle("conn", {"type": "transcribe_stream", "action": "start", "request_id": ""})
    await harness.frame("chunk", request_id="unknown", pcm=_pcm())
    await harness.frame("rewind")
    await harness.frame("start")
    await harness.frame("start")
    await harness.frame("chunk", pcm="not base64!")

    details = [fields["detail"] for event, fields in harness.events if event == "transcription_error"]
    assert details == ["invalid_request", "stream_not_found", "invalid_request", "duplicate_request", "invalid_audio"]
    assert FakeSession.instances[0].cancelled is True
    assert harness.wire.active_sessions("conn") == 0

    await harness.frame("stop")
    await harness.settle()
    assert harness.events[-1] == ("transcription_error", {"request_id": "live-1", "detail": "stream_not_found"})


async def test_limits_streams_per_connection_and_cleans_up(make_harness: Any) -> None:
    harness = make_harness()
    await harness.frame("start", request_id="a")
    await harness.frame("start", request_id="b")
    await harness.frame("start", request_id="c")
    assert harness.events[-1] == ("transcription_error", {"request_id": "c", "detail": "busy"})

    await harness.frame("cancel", request_id="a")
    assert FakeSession.instances[0].cancelled is True
    assert harness.wire.active_sessions("conn") == 1

    await harness.wire.cleanup_connection("conn")
    assert FakeSession.instances[1].cancelled is True
    assert harness.wire.active_sessions("conn") == 0
