"""Live transcription over the WebUI socket.

One frame type, ``transcribe_stream``, carries the whole lifecycle:

``{"type": "transcribe_stream", "action": "start", "request_id": ...}``
    → ``transcription_stream_ready`` (or ``transcription_error``)
``{"action": "chunk", "request_id": ..., "pcm": "<base64 16 kHz mono s16le>"}``
    → ``transcription_partial`` events while the user is talking
``{"action": "stop", "request_id": ...}``
    → ``transcription_result`` with the final text
``{"action": "cancel", "request_id": ...}``
    → nothing; the session is dropped

Sessions belong to the connection that started them and are cancelled when it
closes. Live mode is only offered by the on-device engine; for cloud providers
``start`` answers ``live_unsupported`` and the client falls back to uploading
the finished recording.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from kohaku.audio.live_stt import LiveSTTError, LiveTranscriptionSession
from kohaku.audio.transcript_correction import correct_transcript
from kohaku.audio.transcription import resolve_transcription_config
from kohaku.config.loader import load_config

TRANSCRIBE_STREAM_TYPE = "transcribe_stream"

_MAX_REQUEST_ID_LENGTH = 80
_MAX_STREAMS_PER_CONNECTION = 2
_MAX_CHUNK_BYTES = 64 * 1024

SendEvent = Callable[[Any, str, dict[str, Any]], Awaitable[None]]
SessionFactory = Callable[..., LiveTranscriptionSession]
Corrector = Callable[[str, Path | None], Awaitable[str]]


async def _default_corrector(text: str, config_path: Path | None) -> str:
    return await correct_transcript(text, config_path=config_path)


class LiveTranscriptionWire:
    """Route ``transcribe_stream`` frames to per-connection live sessions."""

    def __init__(
        self,
        send: SendEvent,
        *,
        config_path: Callable[[], Path | None],
        session_factory: SessionFactory = LiveTranscriptionSession,
        corrector: Corrector = _default_corrector,
    ) -> None:
        self._send = send
        self._config_path = config_path
        self._session_factory = session_factory
        self._corrector = corrector
        self._sessions: dict[Any, dict[str, LiveTranscriptionSession]] = {}
        # Request ids whose final text goes through the AI correction pass;
        # decided at start so a settings change mid-recording has no effect.
        self._correct: dict[Any, set[str]] = {}
        self._finishing: dict[Any, set[asyncio.Task[None]]] = {}

    async def handle(self, connection: Any, envelope: dict[str, Any]) -> None:
        request_id = envelope.get("request_id")
        if not isinstance(request_id, str) or not 0 < len(request_id) <= _MAX_REQUEST_ID_LENGTH:
            await self._error(connection, None, "invalid_request")
            return
        action = envelope.get("action")
        if action == "start":
            await self._start(connection, request_id)
        elif action == "chunk":
            await self._chunk(connection, request_id, envelope.get("pcm"))
        elif action == "stop":
            self._stop(connection, request_id)
        elif action == "cancel":
            session = self._sessions.get(connection, {}).pop(request_id, None)
            self._correct.get(connection, set()).discard(request_id)
            if session is not None:
                await session.cancel()
        else:
            await self._error(connection, request_id, "invalid_request")

    async def cleanup_connection(self, connection: Any) -> None:
        self._correct.pop(connection, None)
        for session in self._sessions.pop(connection, {}).values():
            await session.cancel()
        for task in self._finishing.pop(connection, set()):
            task.cancel()

    def active_sessions(self, connection: Any) -> int:
        return len(self._sessions.get(connection, {}))

    async def _start(self, connection: Any, request_id: str) -> None:
        config = resolve_transcription_config(load_config(self._config_path()))
        if not config.enabled:
            await self._error(connection, request_id, "disabled")
            return
        if config.local is None:
            await self._error(connection, request_id, "live_unsupported", provider=config.provider)
            return
        if not config.configured:
            await self._error(connection, request_id, "not_configured", provider=config.provider)
            return
        sessions = self._sessions.setdefault(connection, {})
        if request_id in sessions:
            await self._error(connection, request_id, "duplicate_request")
            return
        if len(sessions) >= _MAX_STREAMS_PER_CONNECTION:
            await self._error(connection, request_id, "busy")
            return

        async def on_partial(text: str) -> None:
            await self._send(connection, "transcription_partial", {"request_id": request_id, "text": text})

        sessions[request_id] = self._session_factory(
            config.local,
            language=config.language,
            max_seconds=float(config.max_duration_sec),
            on_partial=on_partial,
        )
        if config.correct_text:
            self._correct.setdefault(connection, set()).add(request_id)
        await self._send(connection, "transcription_stream_ready", {"request_id": request_id})

    async def _chunk(self, connection: Any, request_id: str, raw: Any) -> None:
        sessions = self._sessions.get(connection, {})
        session = sessions.get(request_id)
        if session is None:
            await self._error(connection, request_id, "stream_not_found")
            return
        try:
            if not isinstance(raw, str) or len(raw) > _MAX_CHUNK_BYTES * 4 // 3 + 4:
                raise LiveSTTError("invalid_audio")
            try:
                body = base64.b64decode(raw, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise LiveSTTError("invalid_audio") from exc
            session.append(body)
        except LiveSTTError as exc:
            sessions.pop(request_id, None)
            self._correct.get(connection, set()).discard(request_id)
            await session.cancel()
            await self._error(connection, request_id, exc.detail)

    def _stop(self, connection: Any, request_id: str) -> None:
        session = self._sessions.get(connection, {}).pop(request_id, None)
        corrections = self._correct.get(connection, set())
        correct = request_id in corrections
        corrections.discard(request_id)
        tasks = self._finishing.setdefault(connection, set())

        async def finish() -> None:
            if session is None:
                await self._error(connection, request_id, "stream_not_found")
                return
            try:
                text = await session.finish()
            except LiveSTTError as exc:
                await self._error(connection, request_id, exc.detail)
                return
            if correct and text:
                text = await self._corrector(text, self._config_path())
            await self._send(connection, "transcription_result", {"request_id": request_id, "text": text})

        # The final pass can take seconds; never block the connection's frame loop.
        task = asyncio.get_running_loop().create_task(finish())
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def _error(
        self,
        connection: Any,
        request_id: str | None,
        detail: str,
        **extra: Any,
    ) -> None:
        payload: dict[str, Any] = {"detail": detail, **extra}
        if request_id is not None:
            payload["request_id"] = request_id
        await self._send(connection, "transcription_error", payload)


__all__ = ["LiveTranscriptionWire", "TRANSCRIBE_STREAM_TYPE"]
