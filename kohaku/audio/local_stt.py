"""On-device speech-to-text engine managed by kohaku.

The engine runs Qwen3-ASR in a child process (``local_stt_worker.py``) that
lives in its own virtualenv under ``<data dir>/local-stt/runtime``. Keeping the
model out of the gateway process means:

* kohaku's own package never depends on PyTorch;
* the hardware is chosen when the worker starts (CPU, a specific CUDA GPU, or
  the Apple GPU), so switching device is a clean restart;
* stopping the worker after an idle period gives all of its RAM/VRAM back to
  whatever else runs on the machine (for example a local LLM).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import platform
import re
import shutil
import sys
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict, cast
from uuid import uuid4

from loguru import logger

from kohaku.config.paths import get_config_path

LOCAL_PROVIDER = "local"
DEFAULT_LOCAL_MODEL = "Qwen/Qwen3-ASR-0.6B"
RUNTIME_REQUIREMENT = "qwen-asr==0.0.6"
RUNTIME_PYTHON_VERSION = "3.12"
PYTHON_OVERRIDE_ENV = "KOHAKU_LOCAL_STT_PYTHON"
DEVICE_PATTERN = re.compile(r"^(cpu|mps|cuda:\d{1,2})$")

_WORKER_PATH = Path(__file__).with_name("local_stt_worker.py")
_START_TIMEOUT_S = 900.0
_REQUEST_TIMEOUT_S = 300.0
_PROBE_TIMEOUT_S = 90.0
_STOP_TIMEOUT_S = 5.0
_CONVERT_TIMEOUT_S = 60.0
_STDERR_TAIL = 40
_INSTALL_LOG_TAIL = 60


@dataclass(frozen=True)
class LocalModelSpec:
    id: str
    label: str
    download_mb: int
    memory_mb: int
    recommended: Literal["cpu", "gpu"]


LOCAL_MODELS: tuple[LocalModelSpec, ...] = (
    LocalModelSpec(
        id="Qwen/Qwen3-ASR-0.6B",
        label="Qwen3-ASR 0.6B",
        download_mb=1800,
        memory_mb=3500,
        recommended="cpu",
    ),
    LocalModelSpec(
        id="Qwen/Qwen3-ASR-1.7B",
        label="Qwen3-ASR 1.7B",
        download_mb=4700,
        memory_mb=8000,
        recommended="gpu",
    ),
)
LOCAL_MODEL_IDS = frozenset(spec.id for spec in LOCAL_MODELS)

# ISO 639 codes accepted by ``transcription.language`` → Qwen3-ASR language names.
QWEN_LANGUAGES: dict[str, str] = {
    "zh": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "ar": "Arabic",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "id": "Indonesian",
    "it": "Italian",
    "ko": "Korean",
    "ru": "Russian",
    "th": "Thai",
    "vi": "Vietnamese",
    "ja": "Japanese",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "fil": "Filipino",
    "tl": "Filipino",
    "fa": "Persian",
    "el": "Greek",
    "ro": "Romanian",
    "hu": "Hungarian",
    "mk": "Macedonian",
}


class LocalSTTError(RuntimeError):
    """Raised when the local engine cannot produce a transcript."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class LocalSTTOptions:
    model: str = DEFAULT_LOCAL_MODEL
    device: str = "cpu"
    threads: int | None = None
    idle_unload_minutes: int = 10


class LocalDevice(TypedDict, total=False):
    id: str
    name: str
    kind: str
    memory_mb: int
    cores: int


class LocalRuntimeStatus(TypedDict):
    installed: bool
    installing: bool
    install_error: str | None
    install_log: list[str]
    engine_state: str
    engine_device: str | None
    engine_model: str | None
    engine_error: str | None


def normalize_device(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    device = value.strip().lower()
    return device if DEVICE_PATTERN.match(device) else None


def qwen_language(code: str | None) -> str | None:
    if not code:
        return None
    return QWEN_LANGUAGES.get(code.strip().lower())


def local_stt_root() -> Path:
    """Engine files live next to the active config (never created on read)."""
    return get_config_path().parent / "local-stt"


def runtime_dir(root: Path | None = None) -> Path:
    return (root or local_stt_root()) / "runtime"


def models_dir(root: Path | None = None) -> Path:
    return (root or local_stt_root()) / "models"


def _venv_python(venv: Path) -> Path:
    if sys.platform == "win32":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def runtime_python(root: Path | None = None) -> Path:
    override = os.environ.get(PYTHON_OVERRIDE_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return _venv_python(runtime_dir(root))


def runtime_installed(root: Path | None = None) -> bool:
    python = runtime_python(root)
    if os.environ.get(PYTHON_OVERRIDE_ENV, "").strip():
        return python.exists()
    return python.exists() and (runtime_dir(root) / ".kohaku-installed").exists()


def _worker_env(root: Path | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("HF_HOME", str(models_dir(root)))
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    return env


def _worker_command(python: Path, *args: str) -> list[str]:
    return [str(python), "-I", str(_WORKER_PATH), *args]


def _tail(lines: deque[str]) -> str:
    return "\n".join(list(lines)[-8:])


# ---------------------------------------------------------------------------
# Hardware discovery
# ---------------------------------------------------------------------------


async def _run_capture(cmd: list[str], *, timeout: float, env: dict[str, str] | None = None) -> str:
    process = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env=env,
    )
    try:
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        with suppress(ProcessLookupError):
            process.kill()
        with suppress(Exception):
            await process.wait()
        raise
    return stdout.decode("utf-8", "replace")


async def _system_devices() -> list[LocalDevice]:
    """Best-effort hardware list that works before the runtime is installed."""
    devices: list[LocalDevice] = [{"id": "cpu", "name": "CPU", "kind": "cpu", "cores": os.cpu_count() or 0}]
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        with suppress(OSError, asyncio.TimeoutError, ValueError):
            out = await _run_capture(
                [
                    nvidia_smi,
                    "--query-gpu=index,name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                timeout=10.0,
            )
            for line in out.splitlines():
                parts = [part.strip() for part in line.split(",")]
                if len(parts) < 3 or not parts[0].isdigit():
                    continue
                device: LocalDevice = {"id": f"cuda:{parts[0]}", "name": parts[1], "kind": "cuda"}
                with suppress(ValueError):
                    device["memory_mb"] = int(float(parts[2]))
                devices.append(device)
    if sys.platform == "darwin" and platform.machine() == "arm64":
        chip = ""
        with suppress(OSError, asyncio.TimeoutError):
            chip = (await _run_capture(["sysctl", "-n", "machdep.cpu.brand_string"], timeout=5.0)).strip()
        devices.append({"id": "mps", "name": f"{chip or 'Apple Silicon'} GPU", "kind": "mps"})
    return devices


def _coerce_devices(raw: Any) -> list[LocalDevice]:
    devices: list[LocalDevice] = []
    if not isinstance(raw, list):
        return devices
    for entry in cast(list[Any], raw):
        if not isinstance(entry, dict):
            continue
        item = cast(dict[str, Any], entry)
        device_id = normalize_device(item.get("id"))
        name = item.get("name")
        if device_id is None or not isinstance(name, str):
            continue
        device: LocalDevice = {"id": device_id, "name": name, "kind": str(item.get("kind") or "")}
        memory = item.get("memory_mb")
        if isinstance(memory, int):
            device["memory_mb"] = memory
        cores = item.get("cores")
        if isinstance(cores, int):
            device["cores"] = cores
        devices.append(device)
    return devices


_device_cache: tuple[str, float, list[LocalDevice]] | None = None


async def list_local_devices(*, refresh: bool = False) -> tuple[list[LocalDevice], str]:
    """Return ``(devices, source)`` where source is ``runtime`` or ``system``.

    When the runtime is installed the worker reports exactly the devices its
    PyTorch build can use. Otherwise a lightweight system probe is used so the
    picker can still show hardware names before the first install.
    """
    global _device_cache
    python = runtime_python()
    if runtime_installed():
        stamp = str(python)
        mtime = python.stat().st_mtime if python.exists() else 0.0
        if not refresh and _device_cache and _device_cache[0] == stamp and _device_cache[1] == mtime:
            return list(_device_cache[2]), "runtime"
        try:
            out = await _run_capture(
                _worker_command(python, "--list-devices"),
                timeout=_PROBE_TIMEOUT_S,
                env=_worker_env(),
            )
            payload: Any = json.loads(out.strip().splitlines()[-1]) if out.strip() else None
            devices = _coerce_devices(
                cast(dict[str, Any], payload).get("devices") if isinstance(payload, dict) else None
            )
            if devices:
                _device_cache = (stamp, mtime, devices)
                return list(devices), "runtime"
        except (OSError, asyncio.TimeoutError, ValueError, IndexError) as exc:
            logger.warning("local STT device probe failed: {}", exc)
    return await _system_devices(), "system"


def device_label(device_id: str, devices: list[LocalDevice]) -> str:
    """Human label for a device id, disambiguating identical GPU names."""
    match = next((device for device in devices if device.get("id") == device_id), None)
    if match is None:
        return "CPU" if device_id == "cpu" else device_id
    name = str(match.get("name") or device_id)
    same = [device for device in devices if device.get("name") == name]
    if len(same) > 1 and device_id.startswith("cuda:"):
        return f"{name} (#{device_id.split(':', 1)[1]})"
    return name


# ---------------------------------------------------------------------------
# Runtime install
# ---------------------------------------------------------------------------


class LocalRuntimeInstaller:
    """Creates the dedicated runtime and downloads the default model."""

    def __init__(self) -> None:
        self.log: deque[str] = deque(maxlen=_INSTALL_LOG_TAIL)
        self.error: str | None = None
        self._task: asyncio.Task[None] | None = None

    @property
    def installing(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self, model: str = DEFAULT_LOCAL_MODEL) -> bool:
        """Begin installing in the background. Returns False if already running."""
        if self.installing:
            return False
        if os.environ.get(PYTHON_OVERRIDE_ENV, "").strip():
            self.error = "python_override"
            return False
        self.error = None
        self.log.clear()
        self._task = asyncio.get_running_loop().create_task(self._install(model))
        return True

    async def _step(self, cmd: list[str], *, env: dict[str, str] | None = None) -> None:
        self.log.append("$ " + " ".join(cmd))
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
        )
        assert process.stdout is not None
        async for raw in process.stdout:
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                self.log.append(line[:400])
        code = await process.wait()
        if code != 0:
            raise LocalSTTError("install_failed", f"exit {code}: {cmd[0]}")

    async def _install(self, model: str) -> None:
        root = local_stt_root()
        venv = runtime_dir(root)
        marker = venv / ".kohaku-installed"
        try:
            root.mkdir(parents=True, exist_ok=True)
            marker.unlink(missing_ok=True)
            python = _venv_python(venv)
            uv = shutil.which("uv")
            if uv:
                await self._step([uv, "venv", "--allow-existing", "--python", RUNTIME_PYTHON_VERSION, str(venv)])
                await self._step([uv, "pip", "install", "--python", str(python), RUNTIME_REQUIREMENT])
            else:
                await self._step([sys.executable, "-m", "venv", str(venv)])
                await self._step([str(python), "-m", "pip", "install", "--upgrade", "pip"])
                await self._step([str(python), "-m", "pip", "install", RUNTIME_REQUIREMENT])
            await self._step(
                _worker_command(python, "--prefetch", "--model", model),
                env=_worker_env(root),
            )
            marker.write_text(json.dumps({"requirement": RUNTIME_REQUIREMENT, "at": time.time()}))
            global _device_cache
            _device_cache = None
            self.log.append("Local speech engine installed.")
        except asyncio.CancelledError:
            self.error = "cancelled"
            raise
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            logger.warning("local STT install failed: {}", exc)


# ---------------------------------------------------------------------------
# Engine (worker process lifecycle)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _EngineKey:
    python: str
    model: str
    device: str
    threads: int | None


class LocalSTTEngine:
    """Owns at most one worker process and serialises requests to it."""

    def __init__(self) -> None:
        self._process: asyncio.subprocess.Process | None = None
        self._key: _EngineKey | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock: asyncio.Lock | None = None
        self._stderr: deque[str] = deque(maxlen=_STDERR_TAIL)
        self._stderr_task: asyncio.Task[None] | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._request_id = 0
        self.state: str = "stopped"
        self.last_error: str | None = None

    # -- loop binding -----------------------------------------------------

    def _bind_loop(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._loop is not loop or self._lock is None:
            if self._process is not None and self._process.returncode is None:
                with suppress(ProcessLookupError):
                    self._process.kill()
            self._process = None
            self._key = None
            self._loop = loop
            self._lock = asyncio.Lock()
            self.state = "stopped"
        return self._lock

    @property
    def device(self) -> str | None:
        return self._key.device if self._key and self.state == "ready" else None

    @property
    def model(self) -> str | None:
        return self._key.model if self._key and self.state == "ready" else None

    # -- public API -------------------------------------------------------

    async def transcribe(self, wav_path: Path, options: LocalSTTOptions, language: str | None) -> str:
        return await self._transcribe({"path": str(wav_path)}, options, language)

    async def transcribe_pcm(
        self,
        pcm: bytes,
        options: LocalSTTOptions,
        language: str | None,
        context: str = "",
    ) -> str:
        """Transcribe raw 16 kHz mono s16le audio (used by live transcription).

        ``context`` is earlier text from the same recording; Qwen3-ASR uses it
        to bias recognition so later words stay consistent with the sentence.
        """
        audio = {"pcm16": base64.b64encode(pcm).decode("ascii")}
        if context:
            audio["context"] = context
        return await self._transcribe(audio, options, language)

    async def _transcribe(
        self,
        audio: dict[str, str],
        options: LocalSTTOptions,
        language: str | None,
    ) -> str:
        lock = self._bind_loop()
        async with lock:
            await self._ensure_started(options)
            text = await self._request(audio, language)
            self._schedule_idle_stop(options.idle_unload_minutes)
            return text

    async def stop(self) -> None:
        lock = self._bind_loop()
        async with lock:
            await self._stop_locked()

    # -- internals ----------------------------------------------------------

    async def _ensure_started(self, options: LocalSTTOptions) -> None:
        python = runtime_python()
        key = _EngineKey(str(python), options.model, options.device, options.threads)
        alive = self._process is not None and self._process.returncode is None
        if alive and self._key == key:
            return
        if alive:
            logger.info("local STT settings changed; restarting worker on {}", options.device)
            await self._stop_locked()
        if not runtime_installed():
            raise LocalSTTError("not_installed")

        args = ["--model", options.model, "--device", options.device]
        if options.threads:
            args += ["--threads", str(options.threads)]
        self.state = "starting"
        self.last_error = None
        self._stderr.clear()
        process = await asyncio.create_subprocess_exec(
            *_worker_command(python, *args),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=_worker_env(),
            limit=1024 * 1024,
        )
        self._process = process
        self._key = key
        self._stderr_task = asyncio.get_running_loop().create_task(self._drain_stderr(process))
        try:
            ready = await asyncio.wait_for(self._read_message(process), timeout=_START_TIMEOUT_S)
        except (asyncio.TimeoutError, LocalSTTError) as exc:
            await self._stop_locked()
            self.state = "error"
            self.last_error = "start_timeout" if isinstance(exc, asyncio.TimeoutError) else str(exc)
            raise LocalSTTError("start_failed", self.last_error) from exc
        if ready.get("event") != "ready":
            await self._stop_locked()
            self.state = "error"
            self.last_error = str(ready.get("error") or "start_failed")
            raise LocalSTTError("start_failed", self.last_error)
        self.state = "ready"
        logger.info(
            "local STT worker ready on {} ({}, {}s)",
            options.device,
            options.model,
            ready.get("load_seconds"),
        )

    async def _drain_stderr(self, process: asyncio.subprocess.Process) -> None:
        stream = process.stderr
        if stream is None:
            return
        with suppress(Exception):
            async for raw in stream:
                line = raw.decode("utf-8", "replace").rstrip()
                if line:
                    self._stderr.append(line[:400])

    async def _read_message(self, process: asyncio.subprocess.Process) -> dict[str, Any]:
        stream = process.stdout
        if stream is None:
            raise LocalSTTError("worker_exited")
        while True:
            raw = await stream.readline()
            if not raw:
                await asyncio.sleep(0.05)  # let the stderr drain catch up
                raise LocalSTTError("worker_exited", _tail(self._stderr))
            with suppress(ValueError):
                message: Any = json.loads(raw)
                if isinstance(message, dict):
                    return cast(dict[str, Any], message)

    async def _request(self, audio: dict[str, str], language: str | None) -> str:
        process = self._process
        if process is None or process.stdin is None:
            raise LocalSTTError("worker_exited")
        self._request_id += 1
        request_id = self._request_id
        payload: dict[str, Any] = {"id": request_id, **audio, "language": language}
        try:
            process.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
            await process.stdin.drain()
            while True:
                message = await asyncio.wait_for(self._read_message(process), timeout=_REQUEST_TIMEOUT_S)
                if message.get("id") == request_id:
                    break
        except (asyncio.TimeoutError, LocalSTTError, ConnectionError, BrokenPipeError) as exc:
            await self._stop_locked()
            self.state = "error"
            self.last_error = "request_timeout" if isinstance(exc, asyncio.TimeoutError) else str(exc)
            raise LocalSTTError("request_failed", self.last_error) from exc
        if message.get("error"):
            raise LocalSTTError("transcribe_failed", str(message["error"]))
        return str(message.get("text") or "").strip()

    def _schedule_idle_stop(self, minutes: int) -> None:
        if self._idle_task is not None:
            self._idle_task.cancel()
            self._idle_task = None
        if minutes <= 0:
            return

        async def _idle() -> None:
            await asyncio.sleep(minutes * 60)
            lock = self._lock
            if lock is None:
                return
            async with lock:
                if self._process is not None:
                    logger.info("local STT worker idle for {} min; unloading", minutes)
                    await self._stop_locked()

        self._idle_task = asyncio.get_running_loop().create_task(_idle())

    async def _stop_locked(self) -> None:
        process, self._process = self._process, None
        self._key = None if process is not None else self._key
        if self._idle_task is not None and self._idle_task is not asyncio.current_task():
            self._idle_task.cancel()
        self._idle_task = None
        if process is not None and process.returncode is None:
            if process.stdin is not None:
                with suppress(Exception):
                    process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), timeout=_STOP_TIMEOUT_S)
            except asyncio.TimeoutError:
                with suppress(ProcessLookupError):
                    process.kill()
                with suppress(Exception):
                    await process.wait()
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            self._stderr_task = None
        if self.state != "error":
            self.state = "stopped"


_ENGINE = LocalSTTEngine()
_INSTALLER = LocalRuntimeInstaller()


def get_local_engine() -> LocalSTTEngine:
    return _ENGINE


def get_local_installer() -> LocalRuntimeInstaller:
    return _INSTALLER


def local_runtime_status() -> LocalRuntimeStatus:
    engine = get_local_engine()
    installer = get_local_installer()
    return {
        "installed": runtime_installed(),
        "installing": installer.installing,
        "install_error": installer.error,
        "install_log": list(installer.log)[-12:],
        "engine_state": engine.state,
        "engine_device": engine.device,
        "engine_model": engine.model,
        "engine_error": engine.last_error,
    }


async def _convert_to_wav(source: Path, target: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise LocalSTTError("ffmpeg_missing")
    process = await asyncio.create_subprocess_exec(
        ffmpeg,
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-ar",
        "16000",
        "-ac",
        "1",
        "-f",
        "wav",
        str(target),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await asyncio.wait_for(process.communicate(), timeout=_CONVERT_TIMEOUT_S)
    except asyncio.TimeoutError as exc:
        with suppress(ProcessLookupError):
            process.kill()
        with suppress(Exception):
            await process.wait()
        raise LocalSTTError("convert_failed", "timeout") from exc
    if process.returncode != 0 or not target.exists():
        raise LocalSTTError("convert_failed", stderr.decode("utf-8", "replace")[-300:])


class LocalTranscriptionProvider:
    """Registry adapter for the local engine (uses default hardware options).

    ``kohaku.audio.transcription`` calls :func:`transcribe_local` directly so it
    can pass the configured device; this adapter exists so the registry's
    adapter contract holds for every provider.
    """

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        language: str | None = None,
        model: str | None = None,
    ) -> None:
        del api_key, api_base
        self.language = language
        self.options = LocalSTTOptions(model=model if model in LOCAL_MODEL_IDS else DEFAULT_LOCAL_MODEL)

    async def transcribe(self, file_path: str | Path) -> str:
        return await transcribe_local(file_path, self.options, language=self.language)


async def transcribe_local(
    file_path: str | Path,
    options: LocalSTTOptions,
    *,
    language: str | None = None,
) -> str:
    """Transcribe *file_path* on this machine. Returns "" when unavailable."""
    source = Path(file_path)
    if not source.exists():
        logger.error("Audio file not found: {}", file_path)
        return ""
    tmp_dir = local_stt_root() / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    wav = tmp_dir / f"{uuid4().hex}.wav"
    try:
        await _convert_to_wav(source, wav)
        return await get_local_engine().transcribe(wav, options, qwen_language(language))
    except LocalSTTError as exc:
        logger.warning("local transcription failed: {}", exc)
        return ""
    finally:
        with suppress(OSError):
            wav.unlink(missing_ok=True)
