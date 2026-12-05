"""Memory storage, transcript archiving, and session checkpoint consolidation."""

# Tool schemas are installed by the ``@tool_parameters`` class decorator at
# runtime; static analyzers cannot observe that it clears ``parameters`` from
# ``__abstractmethods__`` before these classes are instantiated.
# pyright: reportAbstractUsage=false, reportPrivateUsage=false

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import threading
import weakref
from collections.abc import Sequence
from contextlib import contextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Generator, Iterator, Literal, cast
from uuid import uuid4

from loguru import logger

from kohaku.events import NO_EVENTS, ContextCompactionEvent, EventSink
from kohaku.llm_usage.context import llm_usage_source
from kohaku.providers.base import (
    LLMResponse,
    LLMUsage,
    ProviderCallContext,
    ProviderConversationState,
)
from kohaku.providers.error_classification import classify_provider_error
from kohaku.providers.request_budget import (
    DEFAULT_FINALIZED_REQUEST_SAFETY_BUFFER,
    BackendContextOverflow,
    FinalizedRequestBudgetExceeded,
    ProviderRequestRejected,
    RequestPayloadBytesExceeded,
    derive_provider_request_limits,
)
from kohaku.runtime_context import public_history_messages
from kohaku.session.harness_binding import external_binding
from kohaku.session.manager import Session, SessionManager
from kohaku.session.summary import is_summary_checkpoint, session_summary_from_metadata
from kohaku.utils.dream_operation import dream_workspace_lock
from kohaku.utils.gitstore import GitStore, GitStoreError
from kohaku.utils.helpers import (
    content_with_media_breadcrumbs,
    count_text_tokens,
    ensure_dir,
    estimate_prompt_tokens_chain,
    strip_think,
    truncate_text,
    truncate_text_to_tokens,
)
from kohaku.utils.prompt_templates import render_template
from kohaku.utils.workspace_lock import open_workspace_memory_lock
from kohaku.utils.workspace_prompts import (
    WORKSPACE_PROMPT_MAX_CHARS,
    has_workspace_prompt_override,
    load_workspace_prompt_override,
    workspace_prompt_file,
)

if TYPE_CHECKING:
    from kohaku.agent.tools.base import Tool
    from kohaku.agent.tools.registry import ToolRegistry
    from kohaku.utils.llm_runtime import LLMRuntime


# ---------------------------------------------------------------------------
# MemoryStore — pure file I/O layer
# ---------------------------------------------------------------------------


class MemoryStore:
    """Pure file I/O for memory files: MEMORY.md, history.jsonl, SOUL.md, USER.md."""

    _DEFAULT_MAX_HISTORY = 1000
    # Durable files whose real working-tree delta grounds Dream commit messages.
    # Deliberately excludes memory/.dream_cursor so progress bookkeeping never
    # appears as a durable-memory edit in the audit record.
    _DREAM_CONTENT_PATHS = (
        "SOUL.md", "USER.md", "memory/MEMORY.md", "memory/memory_summary.md", "skills",
    )
    _LEGACY_ENTRY_START_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2}[^\]]*)\]\s*")
    _LEGACY_TIMESTAMP_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2})\]\s*")
    _LEGACY_RAW_MESSAGE_RE = re.compile(
        r"^\[\d{4}-\d{2}-\d{2}[^\]]*\]\s+[A-Z][A-Z0-9_]*(?:\s+\[tools:\s*[^\]]+\])?:"
    )

    def __init__(self, workspace: Path, max_history_entries: int = _DEFAULT_MAX_HISTORY,
                 *, sessions_root: Path | None = None):
        workspace = Path(workspace).expanduser().resolve(strict=False)
        ensure_dir(workspace)
        with open_workspace_memory_lock(workspace):
            self.workspace = workspace
            self.max_history_entries = max_history_entries
            self.memory_dir = ensure_dir(workspace / "memory")
            self.memory_file = self.memory_dir / "MEMORY.md"
            self.summary_file = self.memory_dir / "memory_summary.md"
            self.history_file = self.memory_dir / "history.jsonl"
            self.legacy_history_file = self.memory_dir / "HISTORY.md"
            self.soul_file = workspace / "SOUL.md"
            self.user_file = workspace / "USER.md"
            self._cursor_file = self.memory_dir / ".cursor"
            self._dream_cursor_file = self.memory_dir / ".dream_cursor"
            self._corruption_logged = False  # rate-limit invalid cursor warning
            self._malformed_entry_logged = False  # rate-limit bad history shape warning
            self._oversize_logged = False  # rate-limit oversized-entry warning
            self._dream_prompt_oversize_logged = False
            # Values retain only tools, never the issued registry weak key.
            self._dream_tool_bindings: weakref.WeakKeyDictionary[ToolRegistry, dict[str, Tool]] = weakref.WeakKeyDictionary()
            self._append_lock = threading.Lock()  # serialize cursor allocation + append
            self._git = GitStore(workspace, tracked_files=[
                "SOUL.md", "USER.md", "memory/MEMORY.md", "memory/memory_summary.md",
                "memory/.dream_cursor",
                "skills",
            ])
            from kohaku.attachments._media import configured_custody

            configured_custody().declare("memory", self.memory_dir.resolve(strict=True))
            if (self.memory_dir / ".consolidation.pending.json").exists():
                logger.warning(
                    "Found a retired memory receipt at {}. Inspect the file. Remove it after review.",
                    self.memory_dir / ".consolidation.pending.json",
                )
            self._maybe_migrate_legacy_history()

    @property
    def git(self) -> GitStore:
        return self._git

    # -- generic helpers -----------------------------------------------------

    @staticmethod
    def read_file(path: Path) -> str:
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    def _maybe_migrate_legacy_history(self) -> None:
        """One-time upgrade from legacy HISTORY.md to history.jsonl.

        The migration is best-effort and prioritizes preserving as much content
        as possible over perfect parsing.
        """
        if not self.legacy_history_file.exists():
            return
        if self.history_file.exists() and self.history_file.stat().st_size > 0:
            return

        try:
            legacy_text = self.legacy_history_file.read_text(
                encoding="utf-8",
                errors="replace",
            )
        except OSError:
            logger.exception("Failed to read legacy HISTORY.md for migration")
            return

        entries = self._parse_legacy_history(legacy_text)
        try:
            if entries:
                self._write_entries(entries)
                last_cursor = entries[-1]["cursor"]
                self._cursor_file.write_text(str(last_cursor), encoding="utf-8")
                # Default to "already processed" so upgrades do not replay the
                # user's entire historical archive into Dream on first start.
                self._dream_cursor_file.write_text(str(last_cursor), encoding="utf-8")

            backup_path = self._next_legacy_backup_path()
            self.legacy_history_file.replace(backup_path)
            logger.info(
                "Migrated legacy HISTORY.md to history.jsonl ({} entries)",
                len(entries),
            )
        except Exception:
            logger.exception("Failed to migrate legacy HISTORY.md")

    def _parse_legacy_history(self, text: str) -> list[dict[str, Any]]:
        normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not normalized:
            return []

        fallback_timestamp = self._legacy_fallback_timestamp()
        entries: list[dict[str, Any]] = []
        chunks = self._split_legacy_history_chunks(normalized)

        for cursor, chunk in enumerate(chunks, start=1):
            timestamp = fallback_timestamp
            content = chunk
            match = self._LEGACY_TIMESTAMP_RE.match(chunk)
            if match:
                timestamp = match.group(1)
                remainder = chunk[match.end():].lstrip()
                if remainder:
                    content = remainder

            entries.append({
                "cursor": cursor,
                "timestamp": timestamp,
                "content": content,
            })
        return entries

    def _split_legacy_history_chunks(self, text: str) -> list[str]:
        lines = text.split("\n")
        chunks: list[str] = []
        current: list[str] = []
        saw_blank_separator = False

        for line in lines:
            if saw_blank_separator and line.strip() and current:
                chunks.append("\n".join(current).strip())
                current = [line]
                saw_blank_separator = False
                continue
            if self._should_start_new_legacy_chunk(line, current):
                chunks.append("\n".join(current).strip())
                current = [line]
                saw_blank_separator = False
                continue
            current.append(line)
            saw_blank_separator = not line.strip()

        if current:
            chunks.append("\n".join(current).strip())
        return [chunk for chunk in chunks if chunk]

    def _should_start_new_legacy_chunk(self, line: str, current: list[str]) -> bool:
        if not current:
            return False
        if not self._LEGACY_ENTRY_START_RE.match(line):
            return False
        if self._is_raw_legacy_chunk(current) and self._LEGACY_RAW_MESSAGE_RE.match(line):
            return False
        return True

    def _is_raw_legacy_chunk(self, lines: list[str]) -> bool:
        first_nonempty = next((line for line in lines if line.strip()), "")
        match = self._LEGACY_TIMESTAMP_RE.match(first_nonempty)
        if not match:
            return False
        return first_nonempty[match.end():].lstrip().startswith("[RAW]")

    def _legacy_fallback_timestamp(self) -> str:
        try:
            return datetime.fromtimestamp(
                self.legacy_history_file.stat().st_mtime,
            ).strftime("%Y-%m-%d %H:%M")
        except OSError:
            return datetime.now().strftime("%Y-%m-%d %H:%M")

    def _next_legacy_backup_path(self) -> Path:
        candidate = self.memory_dir / "HISTORY.md.bak"
        suffix = 2
        while candidate.exists():
            candidate = self.memory_dir / f"HISTORY.md.bak.{suffix}"
            suffix += 1
        return candidate

    # -- MEMORY.md (long-term facts) -----------------------------------------

    def read_memory(self) -> str:
        return self.read_file(self.memory_file)

    def write_memory(self, content: str) -> None:
        self.memory_file.write_text(content, encoding="utf-8")

    # -- SOUL.md -------------------------------------------------------------

    def read_soul(self) -> str:
        return self.read_file(self.soul_file)

    def write_soul(self, content: str) -> None:
        self.soul_file.write_text(content, encoding="utf-8")

    # -- USER.md -------------------------------------------------------------

    def read_user(self) -> str:
        return self.read_file(self.user_file)

    def write_user(self, content: str) -> None:
        self.user_file.write_text(content, encoding="utf-8")

    # -- history.jsonl — append-only, JSONL format ---------------------------

    def _normalize_history_entry(
        self,
        entry: str,
        *,
        max_chars: int | None = None,
    ) -> str:
        """Return the exact bounded, model-safe text accepted by the journal."""
        limit = max_chars if max_chars is not None else _HISTORY_ENTRY_HARD_CAP
        raw = entry.rstrip()
        content = strip_think(raw)
        if len(content) > limit:
            if not self._oversize_logged:
                self._oversize_logged = True
                logger.warning(
                    "history entry exceeds {} chars ({}); truncating. "
                    "Usually means a caller forgot its own cap; "
                    "further occurrences suppressed.",
                    limit,
                    len(content),
                )
            content = truncate_text(content, limit)
        return content

    def append_history(
        self,
        entry: str,
        *,
        max_chars: int | None = None,
        session_key: str | None = None,
        source: str | None = None,
    ) -> int:
        """Append *entry* to history.jsonl and return its auto-incrementing cursor.

        Entries are passed through `strip_think` to drop template-level leaks
        (e.g. unclosed `<think` prefixes, `<channel|>` markers) before being
        persisted. If the cleaned content is empty but the raw entry wasn't,
        the record is persisted with an empty string rather than falling back
        to the raw leak — otherwise `strip_think`'s guarantees would be
        undone when Dream consumes the journal entry.

        A defensive cap (*max_chars*, default ``_HISTORY_ENTRY_HARD_CAP``) is
        applied as a final safety net: individual callers should cap their own
        content more tightly; this default only exists to catch unintentional
        large writes (e.g. an LLM echoing its input back as a "summary").

        The optional caller-provided source is stored as JSONL metadata rather
        than added to the content Dream may consume. Existing embedded source
        markers remain untrusted text and cannot override this metadata.
        """
        if source is not None and not isinstance(cast(object, source), str):
            raise TypeError("history source must be a string or None")
        ts = datetime.now().strftime("%Y-%m-%d %H:%M")
        raw = entry.rstrip()
        content = self._normalize_history_entry(entry, max_chars=max_chars)
        # Cursor allocation and the append must be atomic: concurrent writers
        # could otherwise read the same current cursor and emit duplicates.
        from kohaku.attachments._media import configured_custody
        from kohaku.attachments.store import AttachmentStore

        with self._append_lock, open_workspace_memory_lock(self.workspace):
            cursor = self._next_cursor()
            if raw and not content:
                logger.debug(
                    "history entry {} stripped to empty (likely template leak); "
                    "persisting empty content to avoid re-polluting Dream input",
                    cursor,
                )
            record = {"cursor": cursor, "timestamp": ts, "content": content}
            if session_key:
                record["session_key"] = session_key
            if source:
                record["source"] = source
            custody = configured_custody()
            with AttachmentStore(custody.root / "attachments", media_root=custody.root).publication(record):
                with open(self.history_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                self._cursor_file.write_text(str(cursor), encoding="utf-8")
        return cursor

    @staticmethod
    def _valid_cursor(value: Any) -> int | None:
        """Non-negative int cursors only; reject bool (``isinstance(True, int)`` is True)."""
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return None
        return value

    def _iter_valid_entries(self) -> Iterator[tuple[dict[str, Any], int]]:
        """Yield ``(entry, cursor)`` for well-formed entries; warn once on corruption."""
        poisoned: Any = None
        malformed_cursor: int | None = None
        for entry in self._read_entries():
            raw = entry.get("cursor")
            if raw is None:
                continue
            cursor = self._valid_cursor(raw)
            if cursor is None:
                poisoned = raw
                continue
            if not self._valid_history_payload(entry):
                malformed_cursor = cursor
                continue
            yield entry, cursor
        if poisoned is not None and not self._corruption_logged:
            self._corruption_logged = True
            logger.warning(
                "history.jsonl contains an invalid cursor ({!r}); dropping it. "
                "Usually caused by an external writer; further occurrences suppressed.",
                poisoned,
            )
        if malformed_cursor is not None and not self._malformed_entry_logged:
            self._malformed_entry_logged = True
            logger.warning(
                "history.jsonl contains a malformed entry at cursor {}; dropping it. "
                "Usually caused by an external writer; further occurrences suppressed.",
                malformed_cursor,
            )

    @staticmethod
    def _valid_history_payload(entry: dict[str, Any]) -> bool:
        if not isinstance(entry.get("timestamp"), str):
            return False
        if not isinstance(entry.get("content"), str):
            return False
        session_key = entry.get("session_key")
        return session_key is None or isinstance(session_key, str)

    def _read_cursor_counter(self) -> int | None:
        """Return the persisted cursor counter when it is usable."""
        if not self._cursor_file.exists():
            return None
        with suppress(ValueError, OSError):
            cursor = int(self._cursor_file.read_text(encoding="utf-8").strip())
            if cursor >= 0:
                return cursor
        return None

    def _next_cursor(self) -> int:
        """Read the current cursor counter and return the next value."""
        cursor_counter = self._read_cursor_counter()
        last = self._read_last_entry() or {}
        last_cursor = self._valid_cursor(last.get("cursor"))
        if cursor_counter is not None:
            if last_cursor is not None:
                return max(cursor_counter, last_cursor) + 1
            max_history_cursor = max((c for _, c in self._iter_valid_entries()), default=0)
            return max(cursor_counter, max_history_cursor) + 1

        # Fast path: trust the tail when intact.  Otherwise scan the whole
        # file and take ``max`` — that stays correct even if the monotonic
        # invariant was broken by external writes.
        if last_cursor is not None:
            return last_cursor + 1
        return max((c for _, c in self._iter_valid_entries()), default=0) + 1

    def read_unprocessed_history(self, since_cursor: int) -> list[dict[str, Any]]:
        """Return history entries with a valid cursor > *since_cursor*."""
        return [e for e, c in self._iter_valid_entries() if c > since_cursor]

    def compact_history(self) -> None:
        """Drop oldest processed entries without discarding pending Dream input."""
        if self.max_history_entries <= 0:
            return
        entries = self._read_entries()
        if len(entries) <= self.max_history_entries:
            return
        last_dream_cursor = self.get_last_dream_cursor()
        first_unprocessed = next(
            (
                index
                for index, entry in enumerate(entries)
                if (
                    (cursor := self._valid_cursor(entry.get("cursor"))) is not None
                    and cursor > last_dream_cursor
                )
            ),
            len(entries),
        )
        keep_from = min(len(entries) - self.max_history_entries, first_unprocessed)
        kept = entries[keep_from:]
        if len(kept) > self.max_history_entries:
            logger.warning(
                "History compaction retained {} unprocessed entries beyond the configured "
                "limit of {}",
                len(kept),
                self.max_history_entries,
            )
        self._write_entries(kept)

    # -- JSONL helpers -------------------------------------------------------

    def _read_entries(self) -> list[dict[str, Any]]:
        """Read all entries from history.jsonl."""
        entries: list[dict[str, Any]] = []
        with suppress(FileNotFoundError):
            with open(self.history_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            parsed: object = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(parsed, dict):
                            entries.append(cast(dict[str, Any], parsed))

        return entries

    def _read_last_entry(self) -> dict[str, Any] | None:
        """Read the last entry from the JSONL file efficiently."""
        try:
            with open(self.history_file, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                if size == 0:
                    return None
                read_size = min(size, 4096)
                f.seek(size - read_size)
                data = f.read().decode("utf-8")
                lines = [line for line in data.split("\n") if line.strip()]
                if not lines:
                    return None
                parsed: object = json.loads(lines[-1])
                return cast(dict[str, Any], parsed) if isinstance(parsed, dict) else None
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
            return None

    def _write_entries(self, entries: list[dict[str, Any]]) -> None:
        """Overwrite history.jsonl with the given entries (atomic write)."""
        tmp_path = self.history_file.with_suffix(self.history_file.suffix + ".tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                for entry in entries:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.history_file)

            # fsync the directory so the rename is durable.
            # On Windows, opening a directory with O_RDONLY raises
            # PermissionError — skip the dir sync there (NTFS
            # journals metadata synchronously).
            with suppress(PermissionError):
                fd = os.open(str(self.history_file.parent), os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    # -- dream cursor --------------------------------------------------------

    def get_last_dream_cursor(self) -> int:
        if self._dream_cursor_file.exists():
            with suppress(ValueError, OSError):
                return int(self._dream_cursor_file.read_text(encoding="utf-8").strip())
        return 0

    def set_last_dream_cursor(self, cursor: int) -> None:
        self._dream_cursor_file.write_text(str(cursor), encoding="utf-8")

    def get_latest_cursor(self) -> int:
        return max(self._next_cursor() - 1, 0)

    @property
    def dream_prompt_file(self) -> Path:
        return workspace_prompt_file(self.workspace, "dream")

    def has_dream_prompt_override(self) -> bool:
        return has_workspace_prompt_override(
            self.dream_prompt_file,
            workspace=self.workspace,
        )

    @staticmethod
    def default_dream_prompt() -> str:
        from kohaku.agent.skills import BUILTIN_SKILLS_DIR

        return render_template(
            "agent/dream.md",
            strip=True,
            skill_creator_path=str(BUILTIN_SKILLS_DIR / "skill-creator" / "SKILL.md"),
        )

    def _dream_template(self) -> str:
        text, original_chars = load_workspace_prompt_override(
            self.dream_prompt_file,
            workspace=self.workspace,
        )
        if text is not None:
            if (
                original_chars > WORKSPACE_PROMPT_MAX_CHARS
                and not self._dream_prompt_oversize_logged
            ):
                self._dream_prompt_oversize_logged = True
                logger.warning(
                    "workspace Dream prompt exceeds {} chars ({}); truncating. "
                    "Further occurrences suppressed.",
                    WORKSPACE_PROMPT_MAX_CHARS, original_chars,
                )
            return text
        return self.default_dream_prompt()

    def build_dream_prompt(self, *, max_entries: int = 20) -> tuple[str, int] | None:
        """Build the Dream prompt with unprocessed history context.

        Returns ``(prompt, last_cursor)`` or ``None`` if nothing to process.

        The current contents of the durable memory files (SOUL.md, USER.md,
        memory/MEMORY.md) reach Dream through the normal agent system context.
        """
        self.reconcile_dream_operation()
        last_cursor = self.get_last_dream_cursor()
        entries = self.read_unprocessed_history(since_cursor=last_cursor)
        if not entries:
            return None

        batch = entries[:max_entries]
        history_text = "\n".join(
            f"[{e['timestamp']}] {truncate_text(e['content'], 1000)}"
            for e in batch
        )
        template = self._dream_template()
        prompt = f"{template}\n\n## Conversation History\n{history_text}"
        return (prompt, batch[-1]["cursor"])

    def dream_content_diff(self) -> str:
        """Structured summary of uncommitted changes to the durable memory files.

        Returns "" when git is unavailable or no content file changed. This is
        the ground-truth input for diff-grounded Dream commit messages.
        """
        if not self._git.is_initialized():
            return ""
        return self._git.summarize_working_tree(list(self._DREAM_CONTENT_PATHS))

    def build_dream_tools(self, *, operation_id: str | None = None) -> ToolRegistry:
        """Build the restricted tool registry used by Dream runs."""
        from kohaku.agent.skills import BUILTIN_SKILLS_DIR
        from kohaku.agent.tools.apply_patch import ApplyPatchTool
        from kohaku.agent.tools.file_state import FileStates
        from kohaku.agent.tools.filesystem import EditFileTool, ReadFileTool, WriteFileTool
        from kohaku.agent.tools.registry import ToolDispatchGuard, ToolRegistry

        tools = ToolRegistry()
        file_states = FileStates()
        workspace = self.workspace
        skills_dir = workspace / "skills"
        skills_dir.mkdir(parents=True, exist_ok=True)

        extra_read = [BUILTIN_SKILLS_DIR] if BUILTIN_SKILLS_DIR.exists() else None
        editable_files = [self.memory_file, self.summary_file, self.soul_file, self.user_file]

        tools.register(ReadFileTool(
            workspace=workspace,
            allowed_dir=workspace,
            extra_read_allowed_dirs=extra_read,
            file_states=file_states,
        ))
        tools.register(EditFileTool(
            workspace=workspace,
            allowed_dir=skills_dir,
            extra_write_allowed_files=editable_files,
            file_states=file_states,
        ))
        tools.register(ApplyPatchTool(
            workspace=workspace,
            allowed_dir=skills_dir,
            extra_write_allowed_files=editable_files,
            file_states=file_states,
        ))
        tools.register(WriteFileTool(
            workspace=workspace,
            allowed_dir=skills_dir,
            extra_write_allowed_files=editable_files,
            file_states=file_states,
        ))
        if operation_id is not None:
            denial = "Dream file tools are unavailable because their operation is no longer current."

            class _DreamOperationDispatchGuard(ToolDispatchGuard):
                def error(self, name: str) -> str | None:
                    try:
                        with dream_workspace_lock(workspace):
                            return None if self._active() else denial
                    except Exception:
                        return denial

                @contextmanager
                def admit(self, name: str) -> Generator[str | None, None, None]:
                    gate = dream_workspace_lock(workspace)
                    try:
                        gate.__enter__()
                    except Exception:
                        yield denial
                        return
                    try:
                        active = self._active()
                    except Exception:
                        active = False
                    if not active:
                        gate.__exit__(None, None, None)
                        yield denial
                        return
                    try:
                        yield None
                    except BaseException:
                        gate.__exit__(*sys.exc_info())
                        raise
                    else:
                        gate.__exit__(None, None, None)

                def _active(self) -> bool:
                    return self_store._git.dream_run_is_active(operation_id)

            self_store = self
            tools.set_dispatch_guard(_DreamOperationDispatchGuard())
        self._record_dream_tools(tools)
        return tools

    def reserve_dream_run(
        self, cursor_before: int, cursor_after: int, *, allow_empty_batch: bool = False,
    ) -> str:
        """Durably fence one history batch before Dream tools are dispatched."""

        return self._git.reserve_dream_run(
            cursor_before, cursor_after, allow_empty_batch=allow_empty_batch,
        )

    def bound_phase2_outputs(self, operation_id: str) -> bool:
        """Validate and bound the versioned output before Dream commits."""
        from kohaku.context.budget import TokenMeter
        from kohaku.context.memory_pipeline import (
            MEMORY_SUMMARY_MARKER,
            atomic_memory_text,
            redact_memory_text,
        )

        with dream_workspace_lock(self.workspace):
            if not self._git.dream_run_is_active(operation_id):
                return False
            if not self.summary_file.is_file() or self.summary_file.is_symlink():
                return False
            summary = self.summary_file.read_text(encoding="utf-8").strip()
            body = summary.removeprefix(MEMORY_SUMMARY_MARKER).strip()
            if (
                not body or not self.memory_file.is_file() or self.memory_file.is_symlink()
                or not self.memory_file.read_text(encoding="utf-8").strip()
            ):
                return False
            for path, budget in ((self.user_file, 500), (self.soul_file, 400), (self.memory_file, None)):
                if path.is_file() and not path.is_symlink():
                    before = path.read_text(encoding="utf-8")
                    after = redact_memory_text(before)
                    if budget is not None:
                        after = TokenMeter.truncate_text(after, budget)
                    if before != after:
                        atomic_memory_text(path, after)
            prefix = MEMORY_SUMMARY_MARKER + "\n\n"
            safe = prefix + TokenMeter.truncate_text(
                redact_memory_text(body), 1500 - TokenMeter.count_text(prefix),
            )
            if TokenMeter.count_text(safe) > 1500:
                safe = TokenMeter.truncate_text(safe, 1500)
            atomic_memory_text(self.summary_file, safe)
            return True

    def finish_dream_run(
        self,
        operation_id: str,
        *,
        completed: bool,
        commit_message: str,
    ) -> str | None:
        """Settle one run's files and cursor through GitStore's durable proof."""

        return self._git.settle_dream_run(
            operation_id,
            completed=completed,
            message=commit_message,
        )

    def reconcile_dream_operation(self) -> None:
        """Resume safe local work or fence Dream while an execution is unresolved."""

        if not self._git.is_initialized():
            return
        record = self._git.dream_operation_status()
        if record is None:
            return
        if record.kind == "restore":
            self._git.reconcile_pending_dream_operation()
            return
        if record.phase == "settling" and record.completion is not None:
            diff_body = self.dream_content_diff()
            message = self.build_dream_commit_message("dream: manual run", diff_body)
            self.finish_dream_run(
                record.operation_id,
                completed=record.completion == "completed",
                commit_message=message,
            )
            return
        raise GitStoreError("A previous Dream run is unresolved; restore its Dream snapshot to continue")

    def _record_dream_tools(self, tools: ToolRegistry) -> None:
        self._dream_tool_bindings[tools] = {
            name: tool for name in tools.tool_names if (tool := tools.get(name)) is not None
        }

    def owns_dream_tools(self, tools: ToolRegistry, workspace: Path) -> bool:
        """Verify live factory issuance for this store, not equivalent tool names."""
        from kohaku.agent.tools.registry import ToolRegistry

        # Weak-key lookup itself permits overloaded equality on subclass keys.
        # Factory issuance uses the exact concrete registry and object identity.
        if type(tools) is not ToolRegistry:
            return False
        snapshot = self._dream_tool_bindings.get(tools)
        if snapshot is None or workspace.resolve(strict=False) != self.workspace:
            return False
        return all(
            (tool := tools.get(name)) is not None
            and tool.name == name and snapshot.get(name) is tool
            for name in tools.tool_names
        )

    def filter_dream_tools(
        self, tools: ToolRegistry, disabled: frozenset[str], workspace: Path,
    ) -> ToolRegistry | None:
        """Issue only a verified registry's current permitted subset."""
        if not self.owns_dream_tools(tools, workspace):
            return None
        filtered = tools.filtered([name for name in tools.tool_names if name not in disabled])
        self._record_dream_tools(filtered)
        return filtered

    @staticmethod
    def dream_run_completed(
        resp: object | None,
    ) -> bool:
        """Return True when the Dream agent reached a normal terminal response."""
        metadata = getattr(resp, "metadata", None)
        if not isinstance(metadata, dict):
            return False
        return cast(dict[str, Any], metadata).get("_stop_reason") == "completed"

    @staticmethod
    def dream_incompletion_reason(
        resp: object | None,
    ) -> str:
        """Human-readable explanation of why a Dream run cannot advance."""
        metadata = getattr(resp, "metadata", None)
        if isinstance(metadata, dict):
            stop_reason = cast(dict[str, Any], metadata).get("_stop_reason", "unknown")
        else:
            stop_reason = "missing response metadata"
        return f"stop_reason: {stop_reason}"

    # -- message formatting utility ------------------------------------------

    @staticmethod
    def _format_messages(messages: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        for message in messages:
            from kohaku.attachments.context import media_paths_for_message

            content = content_with_media_breadcrumbs(
                message.get("role"),
                message.get("content", ""),
                media_paths_for_message(message) or None,
            )
            if not content:
                continue
            tools_used = message.get("tools_used")
            tools = (
                f" [tools: {', '.join(cast(list[str], tools_used))}]"
                if tools_used
                else ""
            )
            raw_timestamp = message.get("timestamp")
            timestamp = str(raw_timestamp) if raw_timestamp is not None else "?"
            role = str(message.get("role") or "unknown")
            lines.append(f"[{timestamp[:16]}] {role.upper()}{tools}: {content}")
        return "\n".join(lines)

    def raw_archive(
        self,
        messages: list[dict[str, Any]],
        *,
        max_chars: int | None = None,
        session_key: str | None = None,
    ) -> str:
        """Persist and return a bounded raw checkpoint when summarization degrades."""
        checkpoint = self._build_raw_checkpoint(messages, max_chars=max_chars)
        self.append_history(checkpoint, session_key=session_key)
        logger.warning(
            "Memory consolidation degraded: raw-archived {} messages", len(messages)
        )
        return checkpoint

    def _build_raw_checkpoint(
        self,
        messages: list[dict[str, Any]],
        *,
        max_chars: int | None = None,
    ) -> str:
        """Build the same bounded checkpoint as :meth:`raw_archive` without writing it."""
        limit = max_chars if max_chars is not None else _RAW_ARCHIVE_MAX_CHARS
        checkpoint = (
            f"[RAW] {len(messages)} messages\n"
            f"{self._format_messages(public_history_messages(messages))}"
        )
        return self._normalize_history_entry(checkpoint, max_chars=limit)

    # ------------------------------------------------------------------
    # Dream helpers
    # ------------------------------------------------------------------

    @staticmethod
    def dream_session_key() -> str:
        """Return a unique session key for a Dream run, e.g. ``dream:20260528-100000``."""
        return f"dream:{datetime.now():%Y%m%d-%H%M%S}"

    @staticmethod
    def build_dream_commit_message(prefix: str, diff_body: str) -> str:
        """Build a Dream commit message grounded in the real working-tree diff.

        *diff_body* is a structured, machine-derived summary of the actual file
        changes (see :meth:`dream_content_diff` /
        :meth:`GitStore.summarize_working_tree`). The LLM narrative is
        deliberately excluded so the audit record (``/dream-log``) reflects the
        filesystem's truth, not the model's self-report.

        An empty *diff_body* yields the bare *prefix*, which ``auto_commit``
        turns into a no-op when there is nothing to stage.
        """
        diff_body = (diff_body or "").strip()
        if not diff_body:
            return prefix
        return f"{prefix}\n\n{diff_body}"

    @staticmethod
    def prune_dream_sessions(sessions: SessionManager, *, keep: int = 10) -> None:
        """Remove the oldest Dream session files, keeping only the N most recent.

        Only current base64url-encoded Dream session keys are considered.
        Non-dream session files are never touched.
        """
        with sessions.locked_session_files() as sessions_dir:
            dream_files: list[tuple[Path, str]] = []
            for path in sessions_dir.glob("*.jsonl"):
                decoded_key = SessionManager.decode_storage_key(path.stem)
                if decoded_key is not None and decoded_key.startswith("dream:"):
                    dream_files.append((path, decoded_key))
            dream_files.sort(key=lambda item: item[0].stat().st_mtime)

            for path, key in dream_files[: max(0, len(dream_files) - keep)]:
                if sessions.delete_session(key):
                    logger.debug("Pruned old dream session: {}", path.stem)
                else:
                    logger.warning("Failed to prune dream session {}", path)


# ---------------------------------------------------------------------------
# Memory ingestion and context-pressure coordination
# ---------------------------------------------------------------------------

# Raw fallbacks use a tighter cap. Completed model summaries may scale with the
# configured generation budget, while append_history() still enforces the
# emergency hard cap against pathological provider output.
_RAW_ARCHIVE_MAX_CHARS = 16_000   # fallback dump (LLM failed)
_HISTORY_ENTRY_HARD_CAP = 64_000  # emergency cap in append_history


class MemoryArchiver:
    """Write durable transcript batches to the Memory ingestion journal.

    The archiver deliberately has no SessionManager dependency: it may read a
    captured transcript batch and append to history.jsonl, but it cannot mutate
    provider continuation state or advance a session watermark.
    """

    def __init__(
        self,
        store: MemoryStore,
        build_messages: Callable[..., list[dict[str, Any]]],
        get_tool_definitions: Callable[[], list[dict[str, Any]]],
        resolve_prompt_context: Callable[[Session], tuple[str | None, Path | None]] | None = None,
    ) -> None:
        self.store = store
        self._build_messages = build_messages
        self._get_tool_definitions = get_tool_definitions
        self._resolve_prompt_context = resolve_prompt_context

    def _raw_checkpoint(
        self,
        messages: list[dict[str, Any]],
        *,
        session_key: str,
        previous_summary: str | None,
        max_tokens: int,
    ) -> str:
        """Persist the failed chunk and return a bounded replacement checkpoint."""
        raw = self.store.raw_archive(messages, session_key=session_key)
        return self._combine_raw_checkpoint(
            raw,
            previous_summary=previous_summary,
            max_tokens=max_tokens,
        )

    @staticmethod
    def _combine_raw_checkpoint(
        raw: str,
        *,
        previous_summary: str | None,
        max_tokens: int,
    ) -> str:
        """Return a bounded checkpoint that preserves prior and newly archived context."""
        token_limit = max(1, max_tokens)
        if not previous_summary:
            return truncate_text_to_tokens(raw, token_limit)

        combined = (
            "[Previous archived context]\n"
            f"{previous_summary}\n\n"
            "[Newly archived raw context]\n"
            f"{raw}"
        )
        bounded = truncate_text_to_tokens(combined, token_limit)
        if bounded == combined:
            return combined

        # Keep evidence from both sides when their full concatenation cannot fit.
        section_limit = max(1, (token_limit - 32) // 2)
        return truncate_text_to_tokens(
            "[Previous archived context]\n"
            f"{truncate_text_to_tokens(previous_summary, section_limit)}\n\n"
            "[Newly archived raw context]\n"
            f"{truncate_text_to_tokens(raw, section_limit)}",
            token_limit,
        )

    async def archive(
        self,
        source_messages: list[dict[str, Any]],
        *,
        runtime: LLMRuntime,
        session_key: str,
        history: list[dict[str, Any]],
        request_tools: list[dict[str, Any]],
        previous_summary: str | None = None,
        input_token_budget: int | None = None,
        fallback_max_tokens: int | None = None,
        provider_state: ProviderConversationState | None = None,
    ) -> str | None:
        """Append the archive prompt to H and persist its summary."""
        if not source_messages:
            return None

        def raw_fallback() -> str:
            return self._raw_checkpoint(
                source_messages,
                session_key=session_key,
                previous_summary=previous_summary,
                max_tokens=(
                    fallback_max_tokens
                    if fallback_max_tokens is not None
                    else runtime.generation.max_tokens
                ),
            )

        prompt = render_template(
            "agent/consolidator_archive.md",
            strip=True,
            archive_count=len(source_messages),
        )
        prompt_message = {"role": "user", "content": prompt}
        provider_context = ProviderCallContext(
            request_limits=derive_provider_request_limits(
                runtime.context_window_tokens,
                runtime.generation.max_tokens,
            ),
            context_window_tokens=runtime.context_window_tokens,
            session_id=session_key,
        )
        call_tools = request_tools
        if provider_state is not None:
            if not runtime.provider.can_resume_conversation_state(
                provider_state,
                runtime.model,
            ):
                return raw_fallback()
            context_tokens = provider_state.payload.get("context_tokens")
            if (
                isinstance(context_tokens, bool)
                or not isinstance(context_tokens, int)
                or context_tokens < 0
            ):
                # An opaque continuation without a bounded server-held context
                # must be rebuilt as a portable request before dispatch.
                provider_state = None
            else:
                pending_messages = [
                    *provider_state.pending_messages,
                    *[
                        dict(message)
                        for message in history
                        if message.get("role") in {"system", "developer"}
                    ],
                    prompt_message,
                ]
                pending_tokens, _ = estimate_prompt_tokens_chain(
                    runtime.provider,
                    runtime.model,
                    pending_messages,
                    [],
                )
                limits = provider_context.request_limits
                input_limit = (
                    limits.effective_total_tokens
                    - max(limits.completion_reserve_tokens or 0, runtime.generation.max_tokens)
                    - limits.safety_buffer_tokens
                    if limits is not None
                    else None
                )
                if input_limit is None or context_tokens + pending_tokens > input_limit:
                    logger.warning(
                        "Memory archive continuation does not fit its local context budget"
                    )
                    return None
        if provider_state is not None:
            instruction_messages: list[dict[str, Any]] = []
            for message in history:
                if message.get("role") not in {"system", "developer"}:
                    break
                instruction_messages.append(dict(message))
            request_messages = [*instruction_messages, prompt_message]
            provider_context = ProviderCallContext(
                conversation_state=provider_state.with_pending_messages([
                    *provider_state.pending_messages,
                    prompt_message,
                ]),
                request_limits=provider_context.request_limits,
                context_window_tokens=runtime.context_window_tokens,
                session_id=session_key,
            )
            call_tools = []
        else:
            request_messages = [
                *[dict(message) for message in history],
                prompt_message,
            ]
        if input_token_budget is not None and provider_state is None:
            estimated, source = estimate_prompt_tokens_chain(
                runtime.provider,
                runtime.model,
                request_messages,
                call_tools,
            )
            if input_token_budget <= 0 or estimated > input_token_budget:
                logger.debug(
                    "Memory archive input does not fit for {}: {}/{} via {}; skipping archive",
                    session_key,
                    estimated,
                    input_token_budget,
                    source,
                )
                return None

        try:
            with llm_usage_source("dream"):
                response = await runtime.provider.chat_with_retry(
                    model=runtime.model,
                    messages=request_messages,
                    tools=call_tools,
                    temperature=runtime.generation.temperature,
                    max_tokens=runtime.generation.max_tokens,
                    reasoning_effort=runtime.generation.reasoning_effort,
                    provider_context=provider_context,
                )
        except FinalizedRequestBudgetExceeded:
            logger.warning("Memory archive finalized request exceeded its local budget")
            return None
        except Exception:
            logger.warning("Memory archive provider call failed, raw-dumping to history")
            return raw_fallback()
        if response.finish_reason in {"error", "length"}:
            logger.warning(
                "Memory archive provider did not complete ({}), raw-dumping to history",
                response.finish_reason,
            )
            return raw_fallback()
        if response.has_tool_calls is True:
            logger.warning("Memory archive provider returned tool calls, raw-dumping to history")
            return raw_fallback()
        summary = response.content
        if not summary or not summary.strip():
            logger.warning("Memory archive provider returned no summary, raw-dumping to history")
            return raw_fallback()
        summary = self.store._normalize_history_entry(summary)
        if not summary:
            logger.warning("Memory archive provider summary was not safe to replay, raw-dumping")
            return raw_fallback()
        if summary != "(nothing)":
            self.store.append_history(summary, session_key=session_key)
        return summary

    async def archive_session(
        self,
        session: Session,
        *,
        archive_end: int,
        runtime: LLMRuntime,
        input_token_budget: int,
    ) -> str | None:
        """Archive a captured session prefix without mutating the session."""
        messages = [
            message for message in session.messages[session.last_archived:archive_end]
            if not message.get("_command") and not is_summary_checkpoint(message)
        ]
        if not messages:
            return None
        session_summary = session_summary_from_metadata(
            session.metadata,
            fallback_last_active=session.updated_at,
        )
        previous_summary = session_summary["text"] if session_summary else None

        if input_token_budget <= 0:
            logger.debug(
                "Memory archive has no safe input budget for {}; skipping archive",
                session.key,
            )
            return None
        prefix = Session(
            key=session.key,
            messages=list(session.messages[:archive_end]),
            last_consolidated=session.last_archived,
        )
        history = prefix.get_history(max_tokens=input_token_budget)
        archive_history = Session(
            key=session.key,
            messages=messages,
        ).get_history()
        if not archive_history or history[-len(archive_history):] != archive_history:
            logger.debug(
                "Memory archive cannot replay the full chunk for {}; skipping archive",
                session.key,
            )
            return None
        channel = session.key.split(":", 1)[0] if ":" in session.key else None
        workspace: Path | None = None
        if self._resolve_prompt_context is not None:
            channel, workspace = self._resolve_prompt_context(session)
        history_messages = self._build_messages(
            history=history,
            current_message=None,
            channel=channel,
            session_summary=session_summary,
            workspace=workspace,
        )
        tools = self._get_tool_definitions()
        return await self.archive(
            messages,
            runtime=runtime,
            session_key=session.key,
            history=history_messages,
            request_tools=tools,
            previous_summary=previous_summary,
            input_token_budget=input_token_budget,
        )


SourceSummaryFailureReason = Literal[
    "local_estimated_admission",
    "backend_context_overflow",
    "payload_bytes",
    "invalid_request_envelope",
    "summary_idle_timeout",
    "summary_overall_timeout",
    "summary_provider_error",
    "summary_empty",
    "summary_truncated",
    "summary_tool_calls",
    "summary_output_limit",
    "unsupported_auxiliary_envelope",
    "no_eligible_evidence",
    "no_progress",
    "fixed_prefix_exceeds_auxiliary_budget",
    "indivisible_source_group_exceeds_auxiliary_budget",
    "eligible_source_chunk_exceeds_auxiliary_budget",
]


@dataclass(frozen=True)
class SourceSummaryResult:
    """A bounded auxiliary result; a failure never supplies fallback evidence."""

    summary: str | None
    provider: str
    model: str
    usage: LLMUsage | None
    status: str
    calls: int
    failure_reason: SourceSummaryFailureReason | None = None
    error_status_code: int | None = None
    error_should_retry: bool | None = None
    error_retry_after_s: float | None = None


class Consolidator:
    """Coordinate session Memory checkpoints through ``MemoryArchiver``."""

    _SAFETY_BUFFER = DEFAULT_FINALIZED_REQUEST_SAFETY_BUFFER

    @staticmethod
    def _route_reports_transport_attempts(provider: object, seen: set[int] | None = None) -> bool:
        """Whether a once-route has a physical-dispatch callback at its leaf."""
        visited: set[int] = set() if seen is None else seen
        if id(provider) in visited:
            return False
        visited.add(id(provider))
        if callable(getattr(provider, "_record_transport_attempt", None)):
            return True
        leaves_value: object = getattr(provider, "_leaves", None)
        if isinstance(leaves_value, (tuple, list)):
            leaves = cast(tuple[object, ...] | list[object], leaves_value)
            return bool(leaves) and all(
                Consolidator._route_reports_transport_attempts(leaf, visited)
                for leaf in leaves
            )
        primary: object = getattr(provider, "_primary", None)
        if primary is not None:
            return Consolidator._route_reports_transport_attempts(primary, visited)
        candidates_value: object = getattr(provider, "_candidates", None)
        if isinstance(candidates_value, (tuple, list)) and candidates_value:
            candidates = cast(tuple[object, ...] | list[object], candidates_value)
            return Consolidator._route_reports_transport_attempts(candidates[0], visited)
        return False

    def __init__(
        self,
        store: MemoryStore,
        sessions: SessionManager,
        build_messages: Callable[..., list[dict[str, Any]]],
        get_tool_definitions: Callable[[], list[dict[str, Any]]],
        resolve_prompt_context: Callable[[Session], tuple[str | None, Path | None]] | None = None,
    ):
        self.store = store
        self.sessions = sessions
        self._build_messages = build_messages
        self._get_tool_definitions = get_tool_definitions
        self.archiver = MemoryArchiver(
            store=store,
            build_messages=build_messages,
            get_tool_definitions=get_tool_definitions,
            resolve_prompt_context=resolve_prompt_context,
        )
        self._locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )

    def get_lock(self, session_key: str) -> asyncio.Lock:
        """Return the shared consolidation lock for one session."""
        return self._locks.setdefault(session_key, asyncio.Lock())

    @staticmethod
    def source_summary_messages(source_messages: list[dict[str, Any]],
                                previous_summary: str | None) -> list[dict[str, Any]]:
        """Build the exact storage-free auxiliary payload for governor preflight."""
        if not source_messages or any(row.get('role') not in {'user', 'assistant', 'tool'}
                                      for row in source_messages):
            raise ValueError('Source summary requires source evidence only')
        # Encode evidence as data instead of replaying tool calls as executable
        # assistant messages. Current runtime/system instructions are excluded.
        payload = json.dumps({'previous_summary': previous_summary, 'events': source_messages},
                             ensure_ascii=False, allow_nan=False)
        return [
            {'role': 'system', 'content': render_template("agent/compaction_summary.md", strip=True)},
            {'role': 'user', 'content': payload},
        ]

    @staticmethod
    def source_prefix_summary_messages(
        historical_prefix: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Replay one verified native historical prefix as bounded summary context."""
        if not historical_prefix or any(
            row.get('role') not in {'system', 'user', 'assistant', 'tool'}
            for row in historical_prefix
        ):
            raise ValueError('Historical prefix summary requires a verified message prefix')
        return [
            *deepcopy(historical_prefix),
            {'role': 'user', 'content': (
                "Summarize only the historical exchange above.\n\n"
                + render_template("agent/compaction_summary.md", strip=True)
            )},
        ]

    @staticmethod
    def flattened_source_summary_messages(
        nodes: Sequence[object],
        previous_summary: str | None,
        *,
        level: int | None = None,
        min_level: int = 0,
        max_chars_budget: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Build progressive flattened-text summary messages without altering source evidence."""
        from kohaku.context.compaction_flatten import render_flattened_source_summary_messages

        return render_flattened_source_summary_messages(
            nodes,
            previous_summary,
            level=level,
            min_level=min_level,
            max_chars_budget=max_chars_budget,
        )

    @staticmethod
    async def summarize_source_chunk(
        source_messages: list[dict[str, Any]],
        previous_summary: str | None,
        *,
        runtime: LLMRuntime,
        max_output_tokens: int = 2048,
        timeout_seconds: float = 60,
        max_transient_retries: int = 0,
    ) -> SourceSummaryResult:
        """Summarize one governor-selected closed chunk without storage effects.

        The governor owns evidence selection, the four-call attempt limit, and
        checkpoint publication. This method never archives, truncates, falls back
        to raw text, supplies tools, or resumes provider conversation state.
        """
        if (type(max_output_tokens) is not int
                or max_output_tokens <= 0
                or not 0 < timeout_seconds <= 60):
            raise ValueError('Invalid source summary limits')
        messages = Consolidator.source_summary_messages(source_messages, previous_summary)
        estimated, _ = estimate_prompt_tokens_chain(runtime.provider, runtime.model, messages, None)
        if estimated + max_output_tokens + Consolidator._SAFETY_BUFFER > runtime.context_window_tokens:
            return SourceSummaryResult(None, runtime.provider.provider_name, runtime.model,
                                       None, 'input_overflow', 0)
        return await Consolidator.summarize_prepared_source_chunk(
            messages, runtime=runtime, max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds, max_transient_retries=max_transient_retries,
        )

    @staticmethod
    async def summarize_prepared_source_chunk(
        messages: list[dict[str, Any]],
        *,
        runtime: LLMRuntime,
        max_output_tokens: int = 2048,
        retained_text_tokens: int | None = None,
        timeout_seconds: float = 60,
        request_deadline_monotonic: float | None = None,
        stream_idle_timeout_seconds: float | None = None,
        source_summary_mode: Literal["prefix", "canonical"] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        on_transport_attempt: Callable[[str], None] | None = None,
        max_transient_retries: int = 0,
    ) -> SourceSummaryResult:
        """Transport one already-built and preflighted auxiliary payload with bounded retries."""
        if (type(max_output_tokens) is not int
                or max_output_tokens <= 0
                or not 0 < timeout_seconds <= 60):
            raise ValueError('Invalid source summary limits')
        if type(max_transient_retries) is not int or max_transient_retries < 0:
            raise ValueError('Invalid max_transient_retries')
        retained = max_output_tokens if retained_text_tokens is None else retained_text_tokens
        if type(retained) is not int or not 0 < retained <= max_output_tokens:
            raise ValueError('Invalid retained source summary limit')
        provider = runtime.provider
        transport_attempts_authoritative = Consolidator._route_reports_transport_attempts(
            provider
        )

        transport_attempts = 0
        non_authoritative_calls = 0

        def record_transport_attempt(kind: str) -> None:
            nonlocal transport_attempts
            transport_attempts += 1
            if on_transport_attempt is not None:
                on_transport_attempt(kind)

        def physical_calls() -> int:
            if transport_attempts or transport_attempts_authoritative:
                return transport_attempts
            return non_authoritative_calls

        provider_context = ProviderCallContext(
            request_limits=derive_provider_request_limits(
                runtime.context_window_tokens,
                max_output_tokens,
            ),
            context_window_tokens=runtime.context_window_tokens,
            stream_idle_timeout_seconds=stream_idle_timeout_seconds,
            request_deadline_monotonic=request_deadline_monotonic,
            single_attempt=request_deadline_monotonic is not None,
            source_summary_mode=source_summary_mode,
            conversation_state=None,
            on_transport_attempt=record_transport_attempt,
        )

        def result(status: str, *, summary: str | None = None,
                   usage: LLMUsage | None = None, calls: int = 0,
                   failure_reason: SourceSummaryFailureReason | None = None,
                   error_status_code: int | None = None,
                   error_should_retry: bool | None = None,
                   error_retry_after_s: float | None = None,
                   ) -> SourceSummaryResult:
            return SourceSummaryResult(
                summary,
                provider.provider_name,
                runtime.model,
                usage,
                status,
                calls,
                failure_reason,
                error_status_code=error_status_code,
                error_should_retry=error_should_retry,
                error_retry_after_s=error_retry_after_s,
            )

        backoff_delays = (1.0, 2.0, 4.0)
        response: LLMResponse | None = None
        for attempt in range(max_transient_retries + 1):
            try:
                if request_deadline_monotonic is None:
                    non_authoritative_calls += 1
                    call_kwargs: dict[str, Any] = {
                        'messages': messages,
                        'tools': tools,
                        'model': runtime.model,
                        'max_tokens': max_output_tokens,
                        'temperature': runtime.generation.temperature,
                        'reasoning_effort': 'none',
                        'provider_context': provider_context,
                    }
                    if tool_choice is not None:
                        call_kwargs['tool_choice'] = tool_choice
                    async with asyncio.timeout(timeout_seconds):
                        response = await provider.chat_once(**call_kwargs)
                else:
                    loop = asyncio.get_running_loop()
                    if loop.time() >= request_deadline_monotonic:
                        return result(
                            'timeout',
                            calls=physical_calls(),
                            failure_reason='summary_overall_timeout',
                        )
                    generation = runtime.generation
                    non_authoritative_calls += 1
                    call_kwargs = {
                        'messages': messages,
                        'tools': tools,
                        'model': runtime.model,
                        'max_tokens': max_output_tokens,
                        'temperature': generation.temperature,
                        'reasoning_effort': 'none',
                        'provider_context': provider_context,
                    }
                    if tool_choice is not None:
                        call_kwargs['tool_choice'] = tool_choice
                    async with asyncio.timeout_at(request_deadline_monotonic):
                        response = await provider.chat_stream_once(**call_kwargs)
            except FinalizedRequestBudgetExceeded:
                return result(
                    'input_overflow',
                    calls=transport_attempts,
                    failure_reason='local_estimated_admission',
                )
            except RequestPayloadBytesExceeded:
                return result(
                    'input_overflow',
                    calls=transport_attempts,
                    failure_reason='payload_bytes',
                )
            except BackendContextOverflow:
                return result(
                    'input_overflow',
                    calls=transport_attempts,
                    failure_reason='backend_context_overflow',
                )
            except ProviderRequestRejected as exc:
                request_rejection_reason: SourceSummaryFailureReason = (
                    'unsupported_auxiliary_envelope'
                    if exc.reason == 'unsupported_auxiliary_envelope'
                    else 'invalid_request_envelope'
                )
                return result(
                    'input_overflow',
                    calls=transport_attempts,
                    failure_reason=request_rejection_reason,
                )
            except TimeoutError:
                deadline_expired = (
                    request_deadline_monotonic is not None
                    and asyncio.get_running_loop().time() >= request_deadline_monotonic
                )
                return result(
                    'timeout',
                    calls=physical_calls(),
                    failure_reason=(
                        'summary_overall_timeout'
                        if deadline_expired
                        else 'summary_idle_timeout'
                    ),
                )
            except Exception:
                return result(
                    'provider_error',
                    calls=physical_calls(),
                    failure_reason='summary_provider_error',
                )

            if (
                response.finish_reason == 'error'
                and response.error_kind not in {'summary_idle_timeout', 'summary_overall_timeout'}
                and attempt < max_transient_retries
            ):
                classification = classify_provider_error(response)
                if (
                    classification.retryable
                    and not classification.context_overflow
                    and not classification.payload_too_large
                ):
                    raw_delay = (
                        classification.retry_after_s
                        if classification.retry_after_s is not None and classification.retry_after_s > 0
                        else backoff_delays[min(attempt, len(backoff_delays) - 1)]
                    )
                    delay = min(10.0, raw_delay)
                    if request_deadline_monotonic is not None:
                        remaining = request_deadline_monotonic - asyncio.get_running_loop().time()
                        if remaining <= 0:
                            return result(
                                'timeout',
                                usage=response.usage,
                                calls=physical_calls() or int(not transport_attempts_authoritative),
                                failure_reason='summary_overall_timeout',
                            )
                        if remaining < delay + 2.0:
                            break
                    await asyncio.sleep(delay)
                    continue
            break

        assert response is not None
        summary = response.content
        calls = physical_calls() or int(not transport_attempts_authoritative)
        if response.error_kind in {'summary_idle_timeout', 'summary_overall_timeout'}:
            return result(
                'timeout',
                usage=response.usage,
                calls=calls,
                failure_reason=cast(
                    Literal['summary_idle_timeout', 'summary_overall_timeout'],
                    response.error_kind,
                ),
            )
        if response.has_tool_calls:
            reason: SourceSummaryFailureReason = 'summary_tool_calls'
            return result('invalid_response', usage=response.usage, calls=calls,
                          failure_reason=reason)
        if response.finish_reason == 'error':
            classification = classify_provider_error(response)
            if classification.context_overflow:
                return result(
                    'input_overflow',
                    usage=response.usage,
                    calls=calls,
                    failure_reason='backend_context_overflow',
                    error_status_code=response.error_status_code,
                    error_should_retry=response.error_should_retry,
                    error_retry_after_s=response.error_retry_after_s,
                )
            if classification.payload_too_large:
                return result(
                    'input_overflow',
                    usage=response.usage,
                    calls=calls,
                    failure_reason='payload_bytes',
                    error_status_code=response.error_status_code,
                    error_should_retry=response.error_should_retry,
                    error_retry_after_s=response.error_retry_after_s,
                )
            return result(
                'provider_error',
                usage=response.usage,
                calls=calls,
                failure_reason='summary_provider_error',
                error_status_code=response.error_status_code,
                error_should_retry=response.error_should_retry,
                error_retry_after_s=response.error_retry_after_s,
            )
        if response.finish_reason != 'stop':
            reason = (
                'summary_truncated'
                if response.finish_reason == 'length'
                else 'summary_provider_error'
            )
            return result('invalid_response', usage=response.usage, calls=calls,
                          failure_reason=reason)
        if not isinstance(summary, str) or not summary.strip():
            return result('invalid_response', usage=response.usage, calls=calls,
                          failure_reason='summary_empty')
        if len(summary) > 64_000:
            return result('invalid_response', usage=response.usage, calls=calls,
                          failure_reason='summary_output_limit')
        if count_text_tokens(summary) > retained + max(1, retained // 10):
            return result('invalid_response', usage=response.usage, calls=calls,
                          failure_reason='summary_truncated')
        return result('complete', summary=summary, usage=response.usage, calls=calls)

    async def summarize_transcript(
        self,
        accepted_messages: list[dict[str, Any]],
        previous_summary: str | None,
        *,
        runtime: LLMRuntime,
        session_key: str,
        tools: list[dict[str, Any]],
        provider_state: ProviderConversationState | None = None,
    ) -> str | None:
        """Summarize the exact transcript prefix already accepted by the model."""
        source_messages = [
            dict(message)
            for message in accepted_messages
            if message.get("role") != "system"
        ]
        if not source_messages:
            return None

        max_output_tokens = max(0, runtime.generation.max_tokens)
        input_token_budget = runtime.context_window_tokens - max_output_tokens
        checkpoint_tokens = min(
            max_output_tokens,
            max(1, (input_token_budget - self._SAFETY_BUFFER) // 2),
        )

        summary = await self.archiver.archive(
            source_messages,
            runtime=runtime,
            session_key=session_key,
            history=accepted_messages,
            request_tools=tools,
            previous_summary=previous_summary,
            input_token_budget=input_token_budget,
            fallback_max_tokens=max(1, checkpoint_tokens),
            provider_state=provider_state,
        )
        if summary is None:
            return None
        return truncate_text_to_tokens(summary, max(1, max_output_tokens))

    async def summarize_provider_compaction(
        self,
        state: ProviderConversationState,
        fallback_messages: list[dict[str, Any]],
        previous_summary: str | None,
        *,
        runtime: LLMRuntime,
        session_key: str,
        tools: list[dict[str, Any]],
    ) -> str | None:
        """Prompt a native compacted state without replaying its raw history."""
        return await self.summarize_transcript(
            fallback_messages,
            previous_summary,
            runtime=runtime,
            session_key=session_key,
            tools=tools,
            provider_state=state,
        )

    @staticmethod
    def _full_replay_history(
        session: Session,
    ) -> list[dict[str, Any]]:
        """Return all messages that can reach the next model prompt."""
        if not session.messages:
            return []
        return session.get_history()

    def estimate_session_prompt_tokens(
        self,
        session: Session,
        *,
        runtime: LLMRuntime,
    ) -> tuple[int, str]:
        """Estimate prompt size from the full replayable session history."""
        history = self._full_replay_history(session)
        channel = session.key.split(":", 1)[0] if ":" in session.key else None
        summary = session_summary_from_metadata(
            session.metadata,
            fallback_last_active=session.updated_at,
        )
        probe_messages = self._build_messages(
            history=history,
            current_message="[token-probe]",
            channel=channel,
            session_summary=summary,
        )
        return estimate_prompt_tokens_chain(
            runtime.provider,
            runtime.model,
            probe_messages,
            self._get_tool_definitions(),
        )

    def _input_token_budget(self, runtime: LLMRuntime) -> int:
        """Available input token budget for consolidation LLM."""
        return (
            runtime.context_window_tokens
            - runtime.generation.max_tokens
            - self._SAFETY_BUFFER
        )

    async def archive_session(
        self,
        session: Session,
        *,
        archive_end: int,
        runtime: LLMRuntime,
    ) -> str | None:
        """Archive one captured session range through the shared Memory path."""
        if external_binding(session.metadata) is not None:
            return None
        return await self.archiver.archive_session(
            session,
            archive_end=archive_end,
            runtime=runtime,
            input_token_budget=self._input_token_budget(runtime),
        )

    async def compact_idle_session(
        self,
        session_key: str,
        *,
        runtime: LLMRuntime,
        max_suffix: int = 0,
        events: EventSink = NO_EVENTS,
    ) -> str | None:
        """Replace archived history with a summary checkpoint.

        ``max_suffix`` is accepted for SDK compatibility and no longer retains
        archived messages. All compaction triggers share checkpoint replay.
        """
        lock = self.get_lock(session_key)
        async with lock:
            self.sessions.invalidate(session_key)
            session = self.sessions.get_or_create(session_key)

            if external_binding(session.metadata) is not None:
                return ""
            archive_start = session.last_archived
            messages_to_archive = list(session.messages[archive_start:])
            has_new_messages = any(
                not message.get("_command") and not is_summary_checkpoint(message)
                for message in messages_to_archive
            )
            if not has_new_messages:
                return ""

            compaction_id = uuid4().hex
            await events.emit(
                ContextCompactionEvent(compaction_id=compaction_id, phase="started"),
            )
            last_active = session.updated_at
            archive_end = archive_start + len(messages_to_archive)
            try:
                summary = await self.archive_session(
                    session, archive_end=archive_end, runtime=runtime,
                )
                if summary:
                    # Concurrent appends remain after the captured boundary.
                    session.commit_summary_checkpoint(
                        summary, insert_at=archive_end, last_active=last_active,
                    )
                    # Resume from the summary and retained transcript, not the old provider history.
                    session.provider_state = None
                    self.sessions.save(session)
            except (Exception, asyncio.CancelledError) as exc:
                await events.emit(
                    ContextCompactionEvent(
                        compaction_id=compaction_id,
                        phase="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
                    ),
                )
                raise
            if not summary:
                await events.emit(
                    ContextCompactionEvent(compaction_id=compaction_id, phase="failed"),
                )
                return None

            await events.emit(
                ContextCompactionEvent(
                    compaction_id=compaction_id,
                    phase="succeeded",
                ),
            )

            logger.info(
                "Idle-session compact for {}: archived={}, visible={}, retained={}, summary={}",
                session_key,
                len(messages_to_archive),
                len(session.get_history()),
                len(session.messages),
                bool(summary),
            )

            return summary
