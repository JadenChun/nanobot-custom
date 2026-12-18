"""Application-level audio transcription service.

This module owns nanobot's transcription behavior: config resolution,
legacy channel fallback, upload validation, temporary-file handling, and
dispatch to provider adapters. It deliberately does not know provider-specific
HTTP details; those live in ``kohaku.providers.transcription``.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from kohaku.audio.local_stt import (
    DEFAULT_LOCAL_MODEL,
    LOCAL_MODEL_IDS,
    LocalSTTOptions,
    runtime_installed,
    transcribe_local,
)
from kohaku.audio.transcription_registry import (
    get_transcription_provider,
    resolve_transcription_provider,
)
from kohaku.config.loader import resolve_env_refs
from kohaku.config.paths import get_media_dir
from kohaku.config.schema import Config, ProviderConfig
from kohaku.providers.registry import find_by_name
from kohaku.utils.media_decode import FileSizeExceeded, save_base64_data_url

TranscriptionProviderName = str

# The on-device engine needs no API key and is the only one with live text.
_DEFAULT_PROVIDER: TranscriptionProviderName = "local"
# ``channels.transcriptionProvider`` used to default to "groq", and saved
# configs carry that value without the user ever choosing it. Only a legacy
# value other than the old default counts as a real choice.
_LEGACY_CHANNEL_DEFAULT: TranscriptionProviderName = "groq"
_MAX_AUDIO_BYTES_FALLBACK = 25 * 1024 * 1024
_AUDIO_MIME_ALLOWED: frozenset[str] = frozenset({
    "audio/aac",
    "audio/flac",
    "audio/m4a",
    "audio/mp4",
    "audio/mpeg",
    "audio/ogg",
    "audio/wav",
    "audio/webm",
    "audio/x-m4a",
    "audio/x-wav",
})


@dataclass(frozen=True)
class EffectiveTranscriptionConfig:
    enabled: bool
    provider: TranscriptionProviderName
    model: str
    language: str | None
    api_key: str = field(repr=False)
    api_base: str
    max_duration_sec: int
    max_upload_mb: int
    local: LocalSTTOptions | None = None
    correct_text: bool = True

    @property
    def is_local(self) -> bool:
        return self.local is not None

    @property
    def configured(self) -> bool:
        if self.local is not None:
            return runtime_installed()
        return bool(self.api_key)


class TranscriptionIngressError(Exception):
    """Stable transcription upload error surfaced to WebUI clients."""

    def __init__(self, detail: str, **extra: Any):
        super().__init__(detail)
        self.detail = detail
        self.extra = extra


def _as_provider(value: Any) -> TranscriptionProviderName | None:
    spec = resolve_transcription_provider(value)
    return spec.name if spec else None


def _legacy_channel_provider(channels: Any) -> TranscriptionProviderName | None:
    provider = _as_provider(getattr(channels, "transcription_provider", None))
    return None if provider == _LEGACY_CHANNEL_DEFAULT else provider


def _provider_config(config: Config, provider: str) -> ProviderConfig | None:
    value = getattr(config.providers, provider, None)
    return value if isinstance(value, ProviderConfig) else None


def _provider_default_api_base(provider: str) -> str | None:
    spec = find_by_name(provider)
    return spec.default_api_base if spec else None


def _resolve_transcription_api_key(
    provider: str,
    provider_cfg: ProviderConfig | None,
) -> str:
    api_key = resolve_env_refs(getattr(provider_cfg, "api_key", None) or "") if provider_cfg else ""
    if api_key:
        return api_key

    spec = find_by_name(provider)
    if provider == "siliconflow":
        env_key = os.environ.get("SILICONFLOW_API_KEY")
        if env_key:
            return env_key

    env_key = spec.env_key if spec else ""
    return os.environ.get(env_key, "") if env_key else ""


def _resolve_transcription_api_base(
    provider: str,
    provider_cfg: ProviderConfig | None,
) -> str:
    api_base = resolve_env_refs(getattr(provider_cfg, "api_base", None) or "") if provider_cfg else ""
    if api_base:
        return api_base
    return _provider_default_api_base(provider) or ""


def _extract_data_url_mime(url: str) -> str | None:
    header, _, _ = url.partition(",")
    if not header.startswith("data:") or ";base64" not in header:
        return None
    return header[5:].split(";", 1)[0].strip().lower() or None


def resolve_transcription_config(config: Config) -> EffectiveTranscriptionConfig:
    """Resolve top-level transcription settings with legacy channel fallback."""
    top = getattr(config, "transcription", None)
    channels = getattr(config, "channels", None)
    provider = (
        _as_provider(getattr(top, "provider", None))
        or _legacy_channel_provider(channels)
        or _DEFAULT_PROVIDER
    )
    spec = get_transcription_provider(provider)
    if spec is None:
        logger.warning("Unknown transcription provider {}; falling back to {}", provider, _DEFAULT_PROVIDER)
        provider = _DEFAULT_PROVIDER
        spec = get_transcription_provider(provider)
    default_model = spec.default_model if spec else ""
    model = (getattr(top, "model", None) or default_model).strip()
    language = getattr(top, "language", None) or getattr(channels, "transcription_language", None)
    common: dict[str, Any] = {
        "enabled": bool(getattr(top, "enabled", True)),
        "provider": provider,
        "language": language,
        "max_duration_sec": int(getattr(top, "max_duration_sec", 120)),
        "max_upload_mb": int(getattr(top, "max_upload_mb", 25)),
        "correct_text": bool(getattr(top, "correct_text", True)),
    }
    if spec is not None and spec.local:
        # A model saved for a cloud provider must not leak into the local engine.
        if model not in LOCAL_MODEL_IDS:
            model = DEFAULT_LOCAL_MODEL
        local_cfg = getattr(top, "local", None)
        return EffectiveTranscriptionConfig(
            **common,
            model=model,
            api_key="",
            api_base="",
            local=LocalSTTOptions(
                model=model,
                device=str(getattr(local_cfg, "device", None) or "cpu"),
                threads=getattr(local_cfg, "threads", None),
                idle_unload_minutes=int(getattr(local_cfg, "idle_unload_minutes", 10)),
            ),
        )
    provider_cfg = _provider_config(config, provider)
    return EffectiveTranscriptionConfig(
        **common,
        model=model,
        api_key=_resolve_transcription_api_key(provider, provider_cfg),
        api_base=_resolve_transcription_api_base(provider, provider_cfg),
    )


async def transcribe_audio_data_url(
    data_url: Any,
    config: EffectiveTranscriptionConfig,
    *,
    duration_ms: Any = None,
) -> str:
    """Validate, persist, transcribe, and remove a WebUI audio data URL."""
    if not isinstance(data_url, str) or not data_url:
        raise TranscriptionIngressError("missing_audio")
    if not config.enabled:
        raise TranscriptionIngressError("disabled")
    if not config.configured:
        raise TranscriptionIngressError("not_configured", provider=config.provider)
    if (
        isinstance(duration_ms, (int, float))
        and duration_ms > (config.max_duration_sec * 1000 + 1000)
    ):
        raise TranscriptionIngressError("duration")
    if _extract_data_url_mime(data_url) not in _AUDIO_MIME_ALLOWED:
        raise TranscriptionIngressError("mime")

    audio_path: str | None = None
    max_bytes = max(
        1,
        config.max_upload_mb * 1024 * 1024 if config.max_upload_mb else _MAX_AUDIO_BYTES_FALLBACK,
    )
    try:
        audio_path = save_base64_data_url(
            data_url,
            get_media_dir("webui-transcription"),
            max_bytes=max_bytes,
        )
    except FileSizeExceeded as exc:
        raise TranscriptionIngressError("size") from exc
    except Exception as exc:
        logger.warning("transcription audio decode failed: {}", exc)
    if not audio_path:
        raise TranscriptionIngressError("decode")

    measured = await measure_audio_duration(audio_path)
    if measured is None:
        raise TranscriptionIngressError("duration")
    if measured > config.max_duration_sec + 1:
        raise TranscriptionIngressError("duration")
    try:
        text = await transcribe_audio_file(audio_path, config)
    finally:
        with suppress(OSError):
            Path(audio_path).unlink(missing_ok=True)
    if not text:
        raise TranscriptionIngressError("empty")
    return text


async def measure_audio_duration(
    file_path: str | Path,
    *,
    timeout_seconds: float = 5.0,
) -> float | None:
    """Measure local audio duration with a bounded ffprobe process."""
    executable = shutil.which("ffprobe")
    if executable is None:
        return None
    process: asyncio.subprocess.Process | None = None
    try:
        process = await asyncio.create_subprocess_exec(
            executable,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
            str(file_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await asyncio.wait_for(
            process.communicate(),
            timeout=timeout_seconds,
        )
    except (OSError, asyncio.TimeoutError, ValueError):
        if process is not None and process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
            with suppress(Exception):
                await process.wait()
        return None
    try:
        value = float(stdout.decode("utf-8", "ignore").strip())
    except ValueError:
        return None
    return value if value > 0 else None


async def transcribe_audio_file(
    file_path: str | Path,
    config: EffectiveTranscriptionConfig,
) -> str:
    """Transcribe *file_path* using the already-resolved transcription config."""
    if not config.enabled or not config.configured:
        return ""
    measured = await measure_audio_duration(file_path)
    if measured is None:
        raise TranscriptionIngressError("duration")
    if measured > config.max_duration_sec + 1:
        raise TranscriptionIngressError("duration")
    if config.local is not None:
        return await transcribe_local(file_path, config.local, language=config.language)
    spec = get_transcription_provider(config.provider)
    if spec is None:
        logger.warning("Unknown transcription provider: {}", config.provider)
        return ""
    provider = spec.load_adapter()(
        api_key=config.api_key,
        api_base=config.api_base or None,
        language=config.language,
        model=config.model,
    )
    return await provider.transcribe(file_path)
