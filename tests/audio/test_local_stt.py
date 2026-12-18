"""Local (on-device) speech-to-text engine: config, settings and worker lifecycle.

The real worker needs PyTorch and Qwen3-ASR; these tests swap in a tiny fake
worker that speaks the same JSON-line protocol so lifecycle logic is exercised
without any model.
"""

from __future__ import annotations

import asyncio
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from kohaku.audio import local_stt
from kohaku.audio.local_stt import (
    DEFAULT_LOCAL_MODEL,
    LocalSTTEngine,
    LocalSTTError,
    LocalSTTOptions,
    device_label,
    normalize_device,
    qwen_language,
)
from kohaku.audio.transcription import resolve_transcription_config, transcribe_audio_file
from kohaku.config.schema import Config
from kohaku.webui.settings_capabilities import (
    capability_settings_payload,
    local_transcription_status_payload,
    update_transcription_settings,
)
from kohaku.webui.settings_contracts import WebUISettingsError

FAKE_WORKER = textwrap.dedent(
    """
    import argparse, base64, json, os, sys
    p = argparse.ArgumentParser()
    p.add_argument("--model"); p.add_argument("--device"); p.add_argument("--threads")
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--prefetch", action="store_true")
    a = p.parse_args()
    out = sys.stdout
    if a.list_devices:
        out.write(json.dumps({"devices": [
            {"id": "cpu", "name": "CPU", "kind": "cpu", "cores": 8},
            {"id": "cuda:0", "name": "NVIDIA RTX A4000", "kind": "cuda", "memory_mb": 16376},
            {"id": "cuda:1", "name": "NVIDIA RTX A4000", "kind": "cuda", "memory_mb": 16376},
            {"id": "bogus", "name": "ignored"},
        ]}) + "\\n")
        sys.exit(0)
    if a.device == "cuda:9":
        out.write(json.dumps({"event": "error", "error": "device_not_found"}) + "\\n")
        sys.exit(2)
    print("noise on stderr", file=sys.stderr)
    out.write("not json\\n")
    out.write(json.dumps({"event": "ready", "device": a.device, "pid": os.getpid()}) + "\\n")
    out.flush()
    for line in sys.stdin:
        req = json.loads(line)
        if req.get("pcm16") is not None:
            size = len(base64.b64decode(req["pcm16"]))
            text = f"pcm|{size}|{req.get('context', '')}|{req.get('language')}"
            out.write(json.dumps({"id": req["id"], "text": text}) + "\\n")
            out.flush()
            continue
        if req["path"].endswith("crash.wav"):
            sys.exit(3)
        text = f"{a.device}|{a.model}|{req.get('language')}|{os.getpid()}"
        out.write(json.dumps({"id": req["id"], "text": "  " + text + "\\n"}) + "\\n")
        out.flush()
    """
)


@pytest.fixture
def fake_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    worker = tmp_path / "fake_worker.py"
    worker.write_text(FAKE_WORKER)
    monkeypatch.setattr(local_stt, "_WORKER_PATH", worker)
    monkeypatch.setenv(local_stt.PYTHON_OVERRIDE_ENV, sys.executable)
    monkeypatch.setattr(local_stt, "_device_cache", None)
    monkeypatch.setattr(local_stt, "local_stt_root", lambda: tmp_path / "local-stt")
    return tmp_path


@pytest.fixture
def no_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(local_stt.PYTHON_OVERRIDE_ENV, raising=False)
    monkeypatch.setattr(local_stt, "local_stt_root", lambda: tmp_path / "missing")


def _wav(tmp_path: Path, name: str = "a.wav") -> Path:
    path = tmp_path / name
    path.write_bytes(b"RIFF")
    return path


def test_device_and_language_normalisation() -> None:
    assert normalize_device(" CUDA:1 ") == "cuda:1"
    assert normalize_device("mps") == "mps"
    assert normalize_device("cuda") is None
    assert normalize_device("gpu1") is None
    assert qwen_language("zh") == "Chinese"
    assert qwen_language("yue") == "Cantonese"
    assert qwen_language("xx") is None
    assert qwen_language(None) is None


def test_device_label_disambiguates_identical_gpus() -> None:
    devices: list[local_stt.LocalDevice] = [
        {"id": "cpu", "name": "CPU"},
        {"id": "cuda:0", "name": "NVIDIA RTX A4000"},
        {"id": "cuda:1", "name": "NVIDIA RTX A4000"},
        {"id": "mps", "name": "Apple M3 GPU"},
    ]
    assert device_label("cpu", devices) == "CPU"
    assert device_label("cuda:1", devices) == "NVIDIA RTX A4000 (#1)"
    assert device_label("mps", devices) == "Apple M3 GPU"
    assert device_label("cuda:7", devices) == "cuda:7"


def test_resolve_local_config_defaults_and_drops_cloud_model(no_runtime: None) -> None:
    config = Config()
    config.transcription.provider = "local"
    config.transcription.model = "whisper-large-v3"
    config.transcription.local.device = "cuda:1"

    effective = resolve_transcription_config(config)

    assert effective.provider == "local"
    assert effective.model == DEFAULT_LOCAL_MODEL
    assert effective.local == LocalSTTOptions(
        model=DEFAULT_LOCAL_MODEL, device="cuda:1", threads=None, idle_unload_minutes=10
    )
    assert effective.api_key == ""
    assert effective.configured is False  # runtime not installed


def test_local_provider_is_configured_once_runtime_exists(fake_runtime: Path) -> None:
    config = Config()
    config.transcription.provider = "qwen_asr"  # alias
    effective = resolve_transcription_config(config)
    assert effective.provider == "local"
    assert effective.configured is True


def test_update_settings_accepts_local_fields_and_validates() -> None:
    config = Config()
    config.transcription.provider = "groq"
    config.transcription.model = "whisper-large-v3"

    changed = update_transcription_settings(
        config,
        {
            "provider": ["local"],
            "local_device": ["CUDA:1"],
            "local_threads": ["6"],
            "local_idle_unload_minutes": ["0"],
        },
    )

    assert changed is True
    assert config.transcription.provider == "local"
    assert config.transcription.model is None  # cloud model dropped
    assert config.transcription.local.device == "cuda:1"
    assert config.transcription.local.threads == 6
    assert config.transcription.local.idle_unload_minutes == 0

    update_transcription_settings(config, {"localThreads": [""]})
    assert config.transcription.local.threads is None

    for bad in (
        {"local_device": ["gpu 2"]},
        {"local_threads": ["0"]},
        {"local_idle_unload_minutes": ["-1"]},
        {"model": ["whisper-1"]},
    ):
        with pytest.raises(WebUISettingsError):
            update_transcription_settings(config, bad)

    assert update_transcription_settings(config, {"model": ["Qwen/Qwen3-ASR-1.7B"]}) is True
    assert config.transcription.model == "Qwen/Qwen3-ASR-1.7B"


def test_update_settings_toggles_ai_correction() -> None:
    config = Config()
    assert config.transcription.correct_text is True
    assert resolve_transcription_config(config).correct_text is True

    assert update_transcription_settings(config, {"correctText": ["false"]}) is True
    assert config.transcription.correct_text is False
    assert resolve_transcription_config(config).correct_text is False
    payload = capability_settings_payload(config, oauth_status=lambda _spec: {"configured": False})
    assert payload["transcription"]["correct_text"] is False

    assert update_transcription_settings(config, {"correctText": ["true"]}) is True
    assert config.transcription.correct_text is True
    assert resolve_transcription_config(config).correct_text is True
    payload = capability_settings_payload(config, oauth_status=lambda _spec: {"configured": False})
    assert payload["transcription"]["correct_text"] is True
    assert update_transcription_settings(config, {"correct_text": ["true"]}) is False
    with pytest.raises(WebUISettingsError):
        update_transcription_settings(config, {"correct_text": ["maybe"]})


def test_capability_payload_lists_local_provider(no_runtime: None) -> None:
    config = Config()
    config.transcription.provider = "local"
    payload = capability_settings_payload(config, oauth_status=lambda _spec: {"configured": False})
    transcription = payload["transcription"]

    providers = {row["name"]: row for row in transcription["providers"]}
    assert providers["local"]["label"] == "On this device"
    assert providers["local"]["configured"] is False
    assert transcription["provider_configured"] is False
    assert transcription["model"] == DEFAULT_LOCAL_MODEL
    assert transcription["local"]["device"] == "cpu"
    assert [model["id"] for model in transcription["local"]["models"]] == [
        "Qwen/Qwen3-ASR-0.6B",
        "Qwen/Qwen3-ASR-1.7B",
    ]


async def test_status_payload_uses_runtime_device_names(fake_runtime: Path) -> None:
    config = Config()
    config.transcription.local.device = "cuda:1"

    payload = await local_transcription_status_payload(config)

    assert payload["device_source"] == "runtime"
    assert payload["selected_device_available"] is True
    assert [(d["id"], d["label"]) for d in payload["devices"]] == [
        ("cpu", "CPU"),
        ("cuda:0", "NVIDIA RTX A4000 (#0)"),
        ("cuda:1", "NVIDIA RTX A4000 (#1)"),
    ]
    assert payload["runtime"]["installed"] is True


async def test_system_probe_reads_nvidia_smi(no_runtime: None, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_capture(cmd: list[str], **_kwargs: Any) -> str:
        if "nvidia-smi" in cmd[0]:
            return "0, NVIDIA GeForce RTX 4090, 24564\n1, NVIDIA RTX A2000, 6138\n"
        return "Apple M3\n"

    monkeypatch.setattr(local_stt.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(local_stt, "_run_capture", fake_capture)
    monkeypatch.setattr(local_stt.sys, "platform", "linux")

    devices, source = await local_stt.list_local_devices()

    assert source == "system"
    assert [(d["id"], d["name"], d.get("memory_mb")) for d in devices] == [
        ("cpu", "CPU", None),
        ("cuda:0", "NVIDIA GeForce RTX 4090", 24564),
        ("cuda:1", "NVIDIA RTX A2000", 6138),
    ]


async def test_engine_reuses_worker_and_restarts_on_device_change(fake_runtime: Path) -> None:
    engine = LocalSTTEngine()
    wav = _wav(fake_runtime)
    try:
        first = await engine.transcribe(wav, LocalSTTOptions(device="cpu"), "Chinese")
        second = await engine.transcribe(wav, LocalSTTOptions(device="cpu"), None)
        assert first.startswith("cpu|Qwen/Qwen3-ASR-0.6B|Chinese|")
        assert first.split("|")[-1] == second.split("|")[-1]  # same worker pid
        assert engine.state == "ready" and engine.device == "cpu"

        moved = await engine.transcribe(wav, LocalSTTOptions(device="cuda:1"), None)
        assert moved.startswith("cuda:1|")
        assert moved.split("|")[-1] != first.split("|")[-1]  # restarted
        assert engine.device == "cuda:1"
    finally:
        await engine.stop()
    assert engine.state == "stopped"


async def test_engine_sends_raw_pcm_with_context(fake_runtime: Path) -> None:
    engine = LocalSTTEngine()
    try:
        plain = await engine.transcribe_pcm(b"\x01\x00" * 800, LocalSTTOptions(), "English")
        hinted = await engine.transcribe_pcm(b"\x00\x00" * 10, LocalSTTOptions(), None, "earlier words")
    finally:
        await engine.stop()
    assert plain == "pcm|1600||English"
    assert hinted == "pcm|20|earlier words|None"


async def test_engine_reports_start_failure(fake_runtime: Path) -> None:
    engine = LocalSTTEngine()
    with pytest.raises(LocalSTTError) as exc:
        await engine.transcribe(_wav(fake_runtime), LocalSTTOptions(device="cuda:9"), None)
    assert exc.value.code == "start_failed"
    assert engine.state == "error"
    assert engine.last_error == "device_not_found"


async def test_engine_recovers_after_worker_crash(fake_runtime: Path) -> None:
    engine = LocalSTTEngine()
    options = LocalSTTOptions()
    try:
        with pytest.raises(LocalSTTError) as exc:
            await engine.transcribe(_wav(fake_runtime, "crash.wav"), options, None)
        assert exc.value.code == "request_failed"
        text = await engine.transcribe(_wav(fake_runtime), options, None)
        assert text.startswith("cpu|")
    finally:
        await engine.stop()


async def test_engine_unloads_after_idle(fake_runtime: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = LocalSTTEngine()
    real_sleep = asyncio.sleep

    async def fast_sleep(delay: float) -> None:
        await real_sleep(0 if delay >= 60 else delay)

    monkeypatch.setattr(local_stt.asyncio, "sleep", fast_sleep)
    await engine.transcribe(_wav(fake_runtime), LocalSTTOptions(idle_unload_minutes=1), None)
    for _ in range(100):
        if engine.state == "stopped":
            break
        await real_sleep(0.02)
    assert engine.state == "stopped"
    assert engine.device is None


async def test_transcribe_audio_file_routes_to_local_engine(
    fake_runtime: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, LocalSTTOptions, str | None]] = []

    async def fake_measure(_path: Any, **_kwargs: Any) -> float:
        return 3.0

    async def fake_local(path: Any, options: LocalSTTOptions, *, language: str | None = None) -> str:
        calls.append((str(path), options, language))
        return "你好"

    monkeypatch.setattr("kohaku.audio.transcription.measure_audio_duration", fake_measure)
    monkeypatch.setattr("kohaku.audio.transcription.transcribe_local", fake_local)
    config = Config()
    config.transcription.provider = "local"
    config.transcription.language = "zh"
    config.transcription.local.device = "mps"

    text = await transcribe_audio_file(_wav(fake_runtime), resolve_transcription_config(config))

    assert text == "你好"
    assert calls[0][1].device == "mps"
    assert calls[0][2] == "zh"


async def test_transcribe_local_cleans_up_and_maps_language(
    fake_runtime: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_convert(_source: Path, target: Path) -> None:
        target.write_bytes(b"RIFF")

    seen: dict[str, Any] = {}

    async def fake_transcribe(wav: Path, options: LocalSTTOptions, language: str | None) -> str:
        seen.update(wav=wav, exists=wav.exists(), language=language)
        return "hola"

    monkeypatch.setattr(local_stt, "_convert_to_wav", fake_convert)
    monkeypatch.setattr(local_stt.get_local_engine(), "transcribe", fake_transcribe)

    text = await local_stt.transcribe_local(_wav(fake_runtime, "in.webm"), LocalSTTOptions(), language="es")

    assert text == "hola"
    assert seen["exists"] is True and seen["language"] == "Spanish"
    assert not Path(seen["wav"]).exists()


async def test_installer_refuses_when_python_override_is_set(fake_runtime: Path) -> None:
    installer = local_stt.LocalRuntimeInstaller()
    assert installer.start() is False
    assert installer.error == "python_override"
