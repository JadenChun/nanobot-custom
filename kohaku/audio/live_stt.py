"""Live (streaming) transcription on top of the local speech engine.

The client streams 16 kHz mono 16-bit PCM while the user is still talking.
A session keeps the audio and re-transcribes the newest *window* whenever
enough new audio has arrived, publishing the text as a partial result.

To keep every pass short, audio before a natural pause is *committed*: it is
transcribed once more as a finished segment and never re-read. The window
therefore stays a few seconds long no matter how long the user talks, and the
final result at stop only needs the uncommitted tail.
"""

from __future__ import annotations

import asyncio
import math
import operator
import sys
from array import array
from collections.abc import Awaitable, Callable
from contextlib import suppress

from loguru import logger

from kohaku.audio.local_stt import LocalSTTError, LocalSTTOptions, get_local_engine, qwen_language

SAMPLE_RATE = 16_000
BYTES_PER_SECOND = SAMPLE_RATE * 2
_FRAME_SAMPLES = 320  # 20 ms
_FRAME_BYTES = _FRAME_SAMPLES * 2

PARTIAL_STEP_S = 0.8  # new audio needed before another partial pass
COMMIT_AFTER_S = 8.0  # look for a pause to commit once the window is this long
MAX_WINDOW_S = 16.0  # commit at the quietest point if no pause was found
MIN_SEGMENT_S = 2.0
# Longest committed segment. Keeps each pass short and, after a backlog (for
# example while the engine was still loading), splits speech at the first
# pauses instead of one long cut that can mix languages; Qwen3-ASR detects one
# language per pass and may drop the other.
MAX_SEGMENT_S = 12.0
TAIL_GUARD_S = 0.6  # never cut right at the live edge
PAUSE_MIN_S = 0.36
IDLE_TIMEOUT_S = 30.0

SPEECH_RMS = 300.0  # ~ -40 dBFS; below this a window is treated as silence
SILENCE_FLOOR_RMS = 150.0

CONTEXT_CHARS = 300  # committed text passed to the next pass as a recognition hint

TranscribePcm = Callable[[bytes, LocalSTTOptions, str | None, str], Awaitable[str]]
PartialCallback = Callable[[str], Awaitable[None]]


class LiveSTTError(Exception):
    """A live session can no longer produce a result."""

    def __init__(self, detail: str, message: str = "") -> None:
        super().__init__(message or detail)
        self.detail = detail


def _default_transcribe(
    pcm: bytes,
    options: LocalSTTOptions,
    language: str | None,
    context: str,
) -> Awaitable[str]:
    return get_local_engine().transcribe_pcm(pcm, options, language, context)


class LiveTranscriptionSession:
    """One live recording: buffer audio, publish partials, return the final text."""

    def __init__(
        self,
        options: LocalSTTOptions,
        *,
        language: str | None,
        max_seconds: float,
        on_partial: PartialCallback,
        transcribe: TranscribePcm | None = None,
        idle_timeout_s: float = IDLE_TIMEOUT_S,
    ) -> None:
        self._options = options
        self._language = qwen_language(language)
        self._max_bytes = int(max(1.0, max_seconds) * BYTES_PER_SECOND)
        self._on_partial = on_partial
        self._transcribe_pcm = transcribe or _default_transcribe
        self._idle_timeout_s = idle_timeout_s
        self._audio = bytearray()
        self._committed: list[str] = []
        self._committed_until = 0
        self._last_pass_end = 0
        self._last_text = ""
        self._last_emitted = ""
        self._wake = asyncio.Event()
        self._pass_lock = asyncio.Lock()
        self._closing = False
        self._closed = False
        self._failure: LiveSTTError | None = None
        self._task = asyncio.get_running_loop().create_task(self._partial_loop())

    @property
    def seconds(self) -> float:
        return len(self._audio) / BYTES_PER_SECOND

    def append(self, pcm: bytes) -> None:
        if self._failure is not None:
            raise self._failure
        if self._closed or self._closing:
            raise LiveSTTError("closed")
        if len(pcm) % 2:
            raise LiveSTTError("invalid_audio")
        if len(self._audio) + len(pcm) > self._max_bytes:
            raise LiveSTTError("duration")
        self._audio += pcm
        self._wake.set()

    async def finish(self) -> str:
        """Stop accepting audio and return the full transcript."""
        if self._closed:
            raise self._failure or LiveSTTError("closed")
        self._closing = True
        self._wake.set()
        with suppress(asyncio.CancelledError):
            await self._task
        try:
            if self._failure is not None:
                raise self._failure
            async with self._pass_lock:
                if self._last_pass_end == len(self._audio):
                    return self._last_text
                return await self._advance()
        except LocalSTTError as exc:
            raise LiveSTTError("engine", str(exc)) from exc
        finally:
            self._release()

    async def cancel(self) -> None:
        self._closing = True
        self._task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await self._task
        self._release()

    def _release(self) -> None:
        self._closed = True
        self._audio = bytearray()

    async def _partial_loop(self) -> None:
        step = int(PARTIAL_STEP_S * BYTES_PER_SECOND)
        while not self._closing:
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self._idle_timeout_s)
            except TimeoutError:
                self._failure = LiveSTTError("idle_timeout")
                self._release()
                return
            self._wake.clear()
            if self._closing:
                return
            if len(self._audio) - self._last_pass_end < step:
                continue
            try:
                async with self._pass_lock:
                    text = await self._advance()
            except LocalSTTError as exc:
                logger.warning("live transcription pass failed: {}", exc)
                self._failure = LiveSTTError("engine", str(exc))
                return
            if text != self._last_emitted:
                self._last_emitted = text
                try:
                    await self._on_partial(text)
                except Exception as exc:  # the client may already be gone
                    logger.debug("live transcription partial not delivered: {}", exc)

    async def _advance(self) -> str:
        """Commit finished segments, transcribe the live tail, return all text."""
        end = len(self._audio)
        while True:
            window = bytes(self._audio[self._committed_until:end])
            seconds = len(window) / BYTES_PER_SECOND
            if seconds <= COMMIT_AFTER_S:
                break
            rms = frame_rms(window)
            latest = min(seconds - TAIL_GUARD_S, MAX_SEGMENT_S)
            cut = find_pause(rms, MIN_SEGMENT_S, latest)
            if cut is None:
                if seconds <= MAX_WINDOW_S:
                    break
                cut = quietest_point(rms, MIN_SEGMENT_S * 2, latest)
            segment = window[:cut]
            if has_speech(frame_rms(segment)):
                text = await self._transcribe(segment)
                if text:
                    self._committed.append(text)
            self._committed_until += cut
        tail = bytes(self._audio[self._committed_until:end])
        tail_text = await self._transcribe(tail) if has_speech(frame_rms(tail)) else ""
        self._last_pass_end = end
        self._last_text = join_segments([*self._committed, tail_text])
        return self._last_text

    async def _transcribe(self, pcm: bytes) -> str:
        context = join_segments(self._committed)[-CONTEXT_CHARS:]
        return (await self._transcribe_pcm(pcm, self._options, self._language, context)).strip()


# -- audio analysis (pure Python; windows are at most ~16 s) -----------------


def frame_rms(pcm: bytes) -> list[float]:
    """RMS level of each 20 ms frame of s16le audio."""
    usable = len(pcm) - len(pcm) % _FRAME_BYTES
    if usable <= 0:
        return []
    samples = array("h")
    samples.frombytes(pcm[:usable])
    if sys.byteorder == "big":
        samples.byteswap()
    levels: list[float] = []
    for start in range(0, len(samples), _FRAME_SAMPLES):
        frame = samples[start:start + _FRAME_SAMPLES]
        levels.append(math.sqrt(sum(map(operator.mul, frame, frame)) / _FRAME_SAMPLES))
    return levels


def has_speech(rms: list[float]) -> bool:
    return bool(rms) and max(rms) >= SPEECH_RMS


def _silence_threshold(rms: list[float]) -> float:
    ordered = sorted(rms)
    noise = ordered[len(ordered) // 10]
    loud = ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))]
    threshold = max(SILENCE_FLOOR_RMS, noise * 2.5)
    return min(threshold, max(SILENCE_FLOOR_RMS, loud * 0.35))


def find_pause(rms: list[float], earliest_s: float, latest_s: float) -> int | None:
    """Byte offset inside the latest pause that overlaps the given range.

    The cut is the middle of the part of the pause inside the range, so a long
    pause (such as trailing silence) that only partly overlaps still counts.
    """
    if not rms:
        return None
    threshold = _silence_threshold(rms)
    frames_per_s = SAMPLE_RATE / _FRAME_SAMPLES
    min_run = max(1, int(PAUSE_MIN_S * frames_per_s))
    first = math.ceil(earliest_s * frames_per_s)
    last = int(latest_s * frames_per_s)
    best: int | None = None
    run_start: int | None = None
    for index, level in enumerate([*rms, math.inf]):
        if level < threshold:
            if run_start is None:
                run_start = index
            continue
        if run_start is not None and index - run_start >= min_run:
            low, high = max(run_start, first), min(index, last)
            if high > low:
                best = (low + high) // 2
        run_start = None
    return None if best is None else best * _FRAME_BYTES


def quietest_point(rms: list[float], earliest_s: float, latest_s: float) -> int:
    """Byte offset at the quietest ~300 ms stretch inside the given range."""
    frames_per_s = SAMPLE_RATE / _FRAME_SAMPLES
    span = 15
    first = max(0, int(earliest_s * frames_per_s))
    last = max(first, min(len(rms) - span, int(latest_s * frames_per_s) - span))
    best_index, best_level = first, math.inf
    for index in range(first, last + 1):
        level = sum(rms[index:index + span])
        if level < best_level:
            best_index, best_level = index, level
    return (best_index + span // 2) * _FRAME_BYTES


# -- joining segment text ------------------------------------------------------

_NO_SPACE_BEFORE = set(",.!?;:%)]}…，。！？；：、）】」』")


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x3000 <= code <= 0x30FF  # CJK punctuation, kana
        or 0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0xFF00 <= code <= 0xFFEF  # full-width forms
    )


def join_segments(parts: list[str]) -> str:
    """Join segment texts; Chinese/Japanese text is joined without spaces."""
    out = ""
    for part in parts:
        text = part.strip()
        if not text:
            continue
        if not out:
            out = text
        elif text[0] in _NO_SPACE_BEFORE or (_is_cjk(out[-1]) and _is_cjk(text[0])):
            out += text
        else:
            out += " " + text
    return out


__all__ = [
    "BYTES_PER_SECOND",
    "LiveSTTError",
    "LiveTranscriptionSession",
    "SAMPLE_RATE",
    "find_pause",
    "frame_rms",
    "has_speech",
    "join_segments",
    "quietest_point",
]
