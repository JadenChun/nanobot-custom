"""Create idle canonical WebUI chats. A spent creation intent is never reused."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from kohaku.security.workspace_access import WorkspaceScope
from kohaku.session.mode_storage import require_namespace_write_access
from kohaku.session.model_selection import (
    SESSION_MODEL_PRESET_METADATA_KEY,
    SESSION_REASONING_EFFORT_METADATA_KEY,
)

if TYPE_CHECKING:
    from kohaku.session.manager import SessionManager
    from kohaku.session.source_store import SourceSnapshot


class AllocationUnknownError(RuntimeError):
    """Only lookup is safe until the source can be positively identified."""


@dataclass(frozen=True)
class SandboxChat:
    identity: str
    digest: str
    title: str
    preset: str
    effort: str | None
    scope: WorkspaceScope

    @property
    def key(self) -> str:
        if not re.fullmatch("[0-9a-f]{64}", self.identity):
            raise ValueError("invalid allocation identity")
        return "websocket:" + self.identity

    def metadata(self) -> dict[str, object]:
        if (self.scope.access_mode != "restricted" or not self.scope.restrict_to_workspace
                or self.scope.selection_source != "user"
                or (self.title and not self.title.strip()) or not self.preset.strip()):
            raise ValueError("expected a confirmed Sandbox chat")
        data: dict[str, object] = {
            "webui": True,
            "workspace_scope": self.scope.metadata(),
            SESSION_MODEL_PRESET_METADATA_KEY: self.preset,
            "_allocation_id": self.identity, "_allocation_digest": self.digest,
        }
        # Without a title, the first completed turn names the chat like any other.
        if self.title:
            data.update(title=self.title, title_user_edited=True)
        if self.effort is not None:
            data[SESSION_REASONING_EFFORT_METADATA_KEY] = self.effort
        return data


class SessionAllocator:
    def __init__(self, sessions: SessionManager):
        self.sessions = sessions

    def _path(self, identity: str) -> Path:
        # The execution directory is private and survives individual chat deletion.
        if not re.fullmatch("[0-9a-f]{64}", identity):
            raise ValueError("invalid allocation identity")
        directory = self.sessions.sessions_dir / ".execution-locks"
        path = directory / (".allocation-" + identity)
        if directory.is_symlink() or path.is_symlink():
            raise AllocationUnknownError("unsafe allocation ledger")
        return path

    def _read_intent(self, identity: str, digest: str) -> tuple[str, str]:
        path = self._path(identity)
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except FileNotFoundError as exc:
            raise AllocationUnknownError("missing allocation intent") from exc
        with os.fdopen(fd, "rb") as stream:
            raw = stream.read(161)
        if not re.fullmatch(b"[0-9a-f]{160}", raw):
            raise AllocationUnknownError("incomplete allocation intent")
        if raw[:64] != digest.encode():
            raise ValueError("allocation payload changed")
        return raw[64:128].decode(), raw[128:].decode()

    def _claim(self, chat: SandboxChat) -> str | None:
        # O_EXCL fences independent processes. Partial intents fail closed.
        if not re.fullmatch("[0-9a-f]{64}", chat.digest):
            raise ValueError("invalid allocation digest")
        binding = hashlib.sha256(json.dumps(chat.metadata(), sort_keys=True).encode()).hexdigest()
        path = self._path(chat.identity)
        directory = path.parent
        directory.mkdir(mode=0o700, exist_ok=True)
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | nofollow, 0o600)
        except FileExistsError:
            previous, _ = self._read_intent(chat.identity, chat.digest)
            if previous != binding:
                raise ValueError("allocation payload changed")
            return None
        incarnation = secrets.token_hex(16)
        with os.fdopen(fd, "wb") as stream:
            stream.write((chat.digest + binding + incarnation).encode())
            stream.flush()
            os.fsync(stream.fileno())
        if os.name != "nt":
            for folder in (directory, directory.parent):
                fd = os.open(folder, os.O_RDONLY | nofollow)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        return incarnation

    def allocate(self, chat: SandboxChat) -> SourceSnapshot:
        require_namespace_write_access(self.sessions.routed_backend)
        with self.sessions.locked_session_files():
            incarnation = self._claim(chat)
        if incarnation:
            self.sessions.create_sandbox_chat(chat, incarnation)
        return self.lookup(chat.identity, chat.digest)

    def lookup(self, identity: str, digest: str) -> SourceSnapshot:
        with self.sessions.locked_session_files():
            _, incarnation = self._read_intent(identity, digest)
            source = self.sessions.read_existing_canonical_source("websocket:" + identity, header_only=True)
            if (source is None or source[1].state.incarnation != incarnation
                    or source[1].state.generation != 0):
                raise AllocationUnknownError("allocation source unavailable or replaced")
            return source[1]
