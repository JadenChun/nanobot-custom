"""Standalone worker for kohaku's local speech-to-text engine.

This file runs inside the dedicated local STT runtime (its own virtualenv with
``qwen-asr`` and PyTorch), never inside the kohaku process. It must not import
``kohaku`` and only depends on the standard library plus the runtime packages,
which are imported dynamically so the main package does not need them.

Modes:

``--list-devices``
    Print one JSON object ``{"devices": [...]}`` describing the hardware the
    runtime can use, then exit.

``--prefetch``
    Download the model weights into the Hugging Face cache, then exit.

default (serve)
    Load the model on ``--device`` and answer JSON-line requests on stdin:
    ``{"id": 1, "path": "/tmp/a.wav", "language": "Chinese"}`` (or
    ``"pcm16": "<base64 16 kHz mono s16le>"`` instead of ``path``, plus an
    optional ``"context"`` text that biases recognition) →
    ``{"id": 1, "text": "...", "language": "Chinese"}`` or
    ``{"id": 1, "error": "..."}``. A ``{"event": "ready", ...}`` line is written
    once the model is loaded. The worker exits when stdin closes, so it never
    outlives the gateway that started it.
"""

from __future__ import annotations

import argparse
import base64
import importlib
import json
import os
import platform
import subprocess
import sys
import time
from typing import Any, TextIO

# Make CUDA device numbering match ``nvidia-smi`` so a saved ``cuda:N`` always
# refers to the same physical card.
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Raw PCM requests (live transcription) are 16-bit little-endian mono at 16 kHz.
PCM_SAMPLE_RATE = 16_000


def _protocol_stream() -> TextIO:
    """Reserve the real stdout for protocol lines; route stray prints to stderr."""
    proto = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return proto


def _emit(stream: TextIO, payload: dict[str, Any]) -> None:
    stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stream.flush()


def _apple_chip_name() -> str:
    try:
        out = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        out = ""
    return out or "Apple Silicon"


def _list_devices(torch: Any) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = [
        {"id": "cpu", "name": "CPU", "kind": "cpu", "cores": os.cpu_count() or 0}
    ]
    try:
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                devices.append({
                    "id": f"cuda:{index}",
                    "name": str(props.name),
                    "kind": "cuda",
                    "memory_mb": int(props.total_memory // (1024 * 1024)),
                })
    except Exception as exc:  # pragma: no cover - depends on drivers
        print(f"cuda probe failed: {exc}", file=sys.stderr)
    try:
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            devices.append({
                "id": "mps",
                "name": f"{_apple_chip_name()} GPU",
                "kind": "mps",
            })
    except Exception as exc:  # pragma: no cover - depends on platform
        print(f"mps probe failed: {exc}", file=sys.stderr)
    return devices


def _dtype_for(torch: Any, device: str) -> Any:
    if device.startswith("cuda"):
        try:
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
        except Exception:
            pass
        return torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32


def _serve(args: argparse.Namespace, proto: TextIO) -> int:
    torch = importlib.import_module("torch")
    if args.threads:
        torch.set_num_threads(args.threads)
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        _emit(proto, {"event": "error", "error": "cuda_unavailable"})
        return 2
    if device.startswith("cuda:"):
        index = int(device.split(":", 1)[1])
        if index >= torch.cuda.device_count():
            _emit(proto, {"event": "error", "error": "device_not_found"})
            return 2
    if device == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            _emit(proto, {"event": "error", "error": "mps_unavailable"})
            return 2

    qwen_asr = importlib.import_module("qwen_asr")
    started = time.perf_counter()
    model = qwen_asr.Qwen3ASRModel.from_pretrained(
        args.model,
        dtype=_dtype_for(torch, device),
        device_map=device,
        max_new_tokens=args.max_new_tokens,
    )
    _emit(proto, {
        "event": "ready",
        "device": device,
        "model": args.model,
        "load_seconds": round(time.perf_counter() - started, 2),
        "pid": os.getpid(),
    })

    numpy = importlib.import_module("numpy")
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        request_id: Any = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            audio: Any
            if request.get("pcm16") is not None:
                samples = numpy.frombuffer(base64.b64decode(request["pcm16"]), dtype="<i2")
                audio = (samples.astype(numpy.float32) / 32768.0, PCM_SAMPLE_RATE)
            else:
                audio = str(request["path"])
            results = model.transcribe(
                audio=audio,
                context=str(request.get("context") or ""),
                language=request.get("language") or None,
            )
            result = results[0]
            _emit(proto, {
                "id": request_id,
                "text": str(getattr(result, "text", "") or "").strip(),
                "language": getattr(result, "language", None),
            })
        except Exception as exc:
            _emit(proto, {"id": request_id, "error": f"{type(exc).__name__}: {exc}"})
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-ASR-0.6B")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--prefetch", action="store_true")
    args = parser.parse_args(argv)

    proto = _protocol_stream()
    if args.list_devices:
        torch = importlib.import_module("torch")
        _emit(proto, {
            "devices": _list_devices(torch),
            "platform": platform.platform(),
            "torch": str(torch.__version__),
        })
        return 0
    if args.prefetch:
        hub = importlib.import_module("huggingface_hub")
        path = hub.snapshot_download(args.model)
        _emit(proto, {"event": "prefetched", "model": args.model, "path": str(path)})
        return 0
    return _serve(args, proto)


if __name__ == "__main__":
    sys.exit(main())
