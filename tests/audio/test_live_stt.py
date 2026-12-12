"""Live (rolling-window) transcription sessions, with a fake recogniser."""

from __future__ import annotations

import asyncio
import math
import struct

import pytest

from kohaku.audio.live_stt import (
    BYTES_PER_SECOND,
    SAMPLE_RATE,
    LiveSTTError,
    LiveTranscriptionSession,
    find_pause,
    frame_rms,
    has_speech,
    join_segments,
)
from kohaku.audio.local_stt import LocalSTTError, LocalSTTOptions


def _tone(seconds: float, amplitude: int = 3000) -> bytes:
    count = int(seconds * SAMPLE_RATE)
    return struct.pack(
        f"<{count}h",
        *(int(amplitude * math.sin(2 * math.pi * 220 * i / SAMPLE_RATE)) for i in range(count)),
    )


def _silence(seconds: float) -> bytes:
    return b"\x00\x00" * int(seconds * SAMPLE_RATE)


class FakeRecogniser:
    """Return a label per call and record what each call received."""

    def __init__(self, error: Exception | None = None) -> None:
        self.calls: list[tuple[float, str | None, str]] = []
        self.error = error

    async def __call__(
        self,
        pcm: bytes,
        options: LocalSTTOptions,
        language: str | None,
        context: str,
    ) -> str:
        if self.error is not None:
            raise self.error
        seconds = len(pcm) / BYTES_PER_SECOND
        self.calls.append((seconds, language, context))
        return f"  part{len(self.calls)} "


async def _noop(_text: str) -> None:
    return None


def _session(recogniser: FakeRecogniser, **kwargs: object) -> LiveTranscriptionSession:
    options: dict[str, object] = {
        "language": None,
        "max_seconds": 120.0,
        "on_partial": _noop,
        "transcribe": recogniser,
    }
    options.update(kwargs)
    return LiveTranscriptionSession(LocalSTTOptions(), **options)  # type: ignore[arg-type]


def test_join_segments_handles_cjk_and_punctuation() -> None:
    assert join_segments(["hello", " world "]) == "hello world"
    assert join_segments(["你好", "世界"]) == "你好世界"
    assert join_segments(["wait", ", then", "", "go."]) == "wait, then go."
    assert join_segments(["好的", "OK"]) == "好的 OK"
    assert join_segments([]) == ""


def test_audio_analysis_finds_pause_between_speech() -> None:
    pcm = _tone(3.0) + _silence(0.6) + _tone(2.0)
    rms = frame_rms(pcm)
    assert len(rms) == int(5.6 * 50)
    assert has_speech(rms)
    assert not has_speech(frame_rms(_silence(1.0)))

    cut = find_pause(rms, 1.0, 5.0)
    assert cut is not None
    assert 3.0 <= cut / BYTES_PER_SECOND <= 3.6
    # A pause outside the allowed range is ignored; one that overlaps it is clipped.
    assert find_pause(rms, 4.0, 5.0) is None
    clipped = find_pause(rms, 3.4, 5.0)
    assert clipped is not None
    assert 3.4 <= clipped / BYTES_PER_SECOND <= 3.6


async def test_partials_are_published_and_final_pass_is_reused() -> None:
    recogniser = FakeRecogniser()
    partials: list[str] = []
    published = asyncio.Event()

    async def on_partial(text: str) -> None:
        partials.append(text)
        published.set()

    session = _session(recogniser, language="zh", on_partial=on_partial)
    session.append(_tone(1.0))
    await asyncio.wait_for(published.wait(), timeout=2)

    assert partials == ["part1"]
    assert recogniser.calls == [(1.0, "Chinese", "")]
    # No new audio since the last pass: the final result reuses it.
    assert await session.finish() == "part1"
    assert len(recogniser.calls) == 1


async def test_long_speech_commits_at_pause_and_passes_context() -> None:
    recogniser = FakeRecogniser()
    session = _session(recogniser)
    session.append(_tone(6.0) + _silence(0.5) + _tone(4.0))

    text = await session.finish()

    assert text == "part1 part2"
    committed, tail = recogniser.calls
    assert 6.0 <= committed[0] <= 6.5  # cut in the middle of the pause
    assert committed[2] == ""
    assert math.isclose(committed[0] + tail[0], 10.5)
    assert tail[2] == "part1"  # committed text biases the next pass


async def test_backlog_is_split_at_the_first_pauses() -> None:
    """Audio that piled up (e.g. while the engine loaded) is not committed as one block."""
    recogniser = FakeRecogniser()
    session = _session(recogniser)
    session.append(_tone(6.0) + _silence(0.7) + _tone(6.0) + _silence(6.0))

    assert await session.finish() == "part1 part2"
    first, second = recogniser.calls
    assert 6.0 <= first[0] <= 6.7  # first sentence on its own
    assert second[2] == "part1"
    assert 6.0 <= second[0] <= 12.0  # second sentence plus part of the silence


async def test_silence_is_not_sent_to_the_recogniser() -> None:
    recogniser = FakeRecogniser()
    session = _session(recogniser)
    session.append(_silence(2.0))
    assert await session.finish() == ""
    assert recogniser.calls == []


async def test_append_rejects_bad_audio_and_overlong_recordings() -> None:
    session = _session(FakeRecogniser(), max_seconds=1.0)
    with pytest.raises(LiveSTTError) as odd:
        session.append(b"\x00")
    assert odd.value.detail == "invalid_audio"
    with pytest.raises(LiveSTTError) as long:
        session.append(_silence(1.5))
    assert long.value.detail == "duration"
    await session.cancel()
    with pytest.raises(LiveSTTError) as closed:
        session.append(_silence(0.1))
    assert closed.value.detail == "closed"


async def test_idle_session_times_out() -> None:
    session = _session(FakeRecogniser(), idle_timeout_s=0.05)
    await asyncio.sleep(0.2)
    with pytest.raises(LiveSTTError) as idle:
        session.append(_tone(0.1))
    assert idle.value.detail == "idle_timeout"
    with pytest.raises(LiveSTTError):
        await session.finish()


async def test_engine_failure_surfaces_as_engine_error() -> None:
    session = _session(FakeRecogniser(error=LocalSTTError("worker crashed")))
    session.append(_tone(0.5))
    with pytest.raises(LiveSTTError) as failure:
        await session.finish()
    assert failure.value.detail == "engine"
