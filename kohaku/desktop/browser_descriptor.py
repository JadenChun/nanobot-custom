"""The file Kohaku Desktop publishes so the gateway can find its in-app browser host.

The descriptor lives next to the gateway's runtime state file (``gateway.json`` becomes
``gateway.browser.json``; ``gateway.<suffix>.json`` becomes ``gateway.<suffix>.browser.json``).
It holds a loopback URL and a bearer token, so it is private (mode 0600) and replaced
atomically. A reader must still treat it as untrusted: the host may have exited since.
"""

from __future__ import annotations

import json
import os
import re
import stat
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

from kohaku.security.network import is_loopback_host

MAX_DESCRIPTOR_BYTES = 4096
_TOKEN = re.compile(r"^[A-Za-z0-9_-]{16,256}$")
_MAX_PID = 2**31 - 1


def descriptor_path(state_path: Path) -> Path:
    """The descriptor beside ``state_path``, which is the runtime state file of one instance."""
    return state_path.with_suffix(".browser.json")


def valid_host_url(value: object) -> bool:
    """Plain ``http://<loopback>:<port>`` with no path, credentials, query or fragment."""
    if not isinstance(value, str) or len(value) > 256:
        return False
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        return False
    return (
        parts.scheme == "http"
        and parts.hostname is not None
        and is_loopback_host(parts.hostname)
        and port is not None
        and 0 < port < 65536
        and parts.username is None
        and parts.password is None
        and parts.path in {"", "/"}
        and not parts.query
        and not parts.fragment
    )


def valid_token(value: object) -> bool:
    return isinstance(value, str) and _TOKEN.fullmatch(value) is not None


def valid_pid(value: object) -> bool:
    return type(value) is int and 0 < value <= _MAX_PID


def write_descriptor(state_path: Path, *, url: str, token: str, pid: int) -> Path:
    """Publish the descriptor atomically with owner-only permissions."""
    path = descriptor_path(state_path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = {"url": url.rstrip("/"), "token": token, "pid": pid, "written_at": time.time()}
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    staged = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            json.dump(payload, output)
            output.flush()
            os.fsync(output.fileno())
        staged.chmod(0o600)
        os.replace(staged, path)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return path


def clear_descriptor(state_path: Path, *, pid: int) -> bool:
    """Remove the descriptor if this host (``pid``) wrote it. Another host's file is left alone."""
    path = descriptor_path(state_path)
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_DESCRIPTOR_BYTES + 1)
        recorded = json.loads(raw) if len(raw) <= MAX_DESCRIPTOR_BYTES else None
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        # An unreadable file cannot be anyone's live descriptor.
        recorded = None
    if isinstance(recorded, dict) and cast(dict[str, object], recorded).get("pid") != pid:
        return False
    with suppress(FileNotFoundError):
        path.unlink()
    return True


@dataclass(frozen=True, slots=True)
class HostDescriptor:
    url: str
    token: str = field(repr=False)
    pid: int


def pid_alive(pid: int) -> bool:
    # Not ``os.kill(pid, 0)``: on Windows that sends CTRL_C_EVENT to the process.
    from kohaku.process_runtime import process_is_running

    return process_is_running(pid)


def _read_private(path: Path) -> bytes | None:
    """The file's bytes if it is a regular file this user owns and nobody else can read."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return None
        if os.name == "posix" and (info.st_uid != os.geteuid() or info.st_mode & 0o077):
            return None
        with os.fdopen(fd, "rb", closefd=False) as handle:
            return handle.read(MAX_DESCRIPTOR_BYTES + 1)
    finally:
        os.close(fd)


def read_descriptor(state_path: Path) -> HostDescriptor | None:
    """The published host, or None when absent, malformed, oversized or its process is gone.

    The file is untrusted input: only a private file this user owns, with a loopback URL, a
    well-formed token and a live pid, passes.
    """
    path = descriptor_path(state_path)
    if path.is_symlink():  # O_NOFOLLOW covers this where it exists; Windows has no such flag
        return None
    raw = _read_private(path)
    if raw is None or len(raw) > MAX_DESCRIPTOR_BYTES:
        return None
    try:
        decoded: object = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(decoded, dict):
        return None
    data = cast(dict[str, object], decoded)
    if set(data) != {"url", "token", "pid", "written_at"}:
        return None
    url, token, pid = data["url"], data["token"], data["pid"]
    if not (valid_host_url(url) and valid_token(token) and valid_pid(pid)):
        return None
    if not pid_alive(cast(int, pid)):
        return None
    return HostDescriptor(url=cast(str, url).rstrip("/"), token=cast(str, token), pid=cast(int, pid))
