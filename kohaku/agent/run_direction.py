"""Safe working-direction extraction and origin-bound tracking for live runs."""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

MAX_DIRECTION_CHARS = 96
MAX_RAW_NOTE_CHARS = 4096
MAX_RAW_PLAN_STEP_CHARS = 512
_MAX_RETIRED_RUNS = 4096

_THINK_BLOCK_RE = re.compile(
    r"<(think|thinking|thought)>[\s\S]*?</\1>",
    re.IGNORECASE,
)
_UNCLOSED_THINK_RE = re.compile(
    r"<(?:think|thinking|thought)(?:>|(?![A-Za-z0-9_\-:>/]))",
    re.IGNORECASE,
)
_ORPHAN_CLOSE_THINK_RE = re.compile(
    r"</(?:think|thinking|thought)>",
    re.IGNORECASE,
)
_FENCE_BACKTICK_RE = re.compile(r"```")
_FENCE_TILDE_RE = re.compile(r"~~~")
_FENCE_BACKTICK_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_FENCE_TILDE_BLOCK_RE = re.compile(r"~~~[\s\S]*?~~~")
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_SHELL_PROMPT_LINE_RE = re.compile(r"^\s*\$\s+.*$", re.MULTILINE)
_IMAGE_MD_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_MD_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_URL_RE = re.compile(
    r"(?:https?|wss?|ftp|file)://[^\s<>\"')\]}]+",
    re.IGNORECASE,
)
_BEARER_BASIC_RE = re.compile(
    r"\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+",
    re.IGNORECASE,
)
_QUERY_SECRET_RE = re.compile(
    r"[?&](?:api_?key|access_?token|auth_?token|refresh_?token|id_?token|token|secret|password|passwd|auth|signature|sig|key)=[^\s&#]+",
    re.IGNORECASE,
)
_ENV_SECRET_RE = re.compile(
    r"(^|[\s;,({])(?:[A-Z0-9_]*?(?:API[_-]?KEY|ACCESS[_-]?TOKEN|AUTH[_-]?TOKEN|REFRESH[_-]?TOKEN|ID[_-]?TOKEN|TOKEN|SECRET|PASSWORD|PASSWD|AUTH|CREDENTIAL|PRIVATE[_-]?KEY|ACCESS[_-]?KEY|SECRET[_-]?KEY)[A-Z0-9_]*)\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s;,)}]+)",
    re.IGNORECASE,
)
_CLI_SECRET_FLAG_RE = re.compile(
    r"--(?:api-?key|access-?token|auth-?token|token|secret|password|auth)(?:=|\s+)(?:\"[^\"]*\"|'[^']*'|[^\s]+)",
    re.IGNORECASE,
)
_HEADER_SECRET_RE = re.compile(
    r"[\"']?(?:authorization|api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password)[\"']?\s*[:=]\s*(?:\"[^\"]*\"|'[^']*'|[^\s,;}]+)",
    re.IGNORECASE,
)
_TOKEN_PREFIX_RE = re.compile(
    r"\b(?:(?:sk(?:-proj|-ant)?|xox[baprs]?|xapp)[-_][A-Za-z0-9._-]{8,}|(?:gh[pousr]_[A-Za-z0-9]{12,}|github_pat_[A-Za-z0-9_]{16,})|(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[0-9A-Za-z_-]{20,}|\d{6,12}:[A-Za-z0-9_-]{20,}|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9._-]{8,}\.[A-Za-z0-9._-]{4,})\b"
)
_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]+-----[\s\S]*?(?:-----END [A-Z0-9 ]+-----|$)",
)
_HOME_MAC_RE = re.compile(r"/Users/[^/\s\"']+")
_HOME_LINUX_RE = re.compile(r"/home/[^/\s\"']+")
_HOME_WIN_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+")
_TMP_PRIVATE_RE = re.compile(r"/private/tmp/[^\s\"']+")
_TMP_RE = re.compile(r"/tmp/[^\s\"']+")
_VAR_FOLDERS_RE = re.compile(r"/var/folders/[^\s\"']+")
_TOOL_RESULTS_RE = re.compile(r"/\.(?:nanobot|kohaku)/tool-results/[^\s\"']+")
_MD_LINE_PREFIX_RE = re.compile(
    r"^\s{0,3}(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s?)",
    re.MULTILINE,
)
_MD_EMPHASIS_RE = re.compile(r"(?<!\w)(?:[*_]+|~~+)|(?:[*_]+|~~+)(?!\w)")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
_SENTENCE_END_RE = re.compile(r"([。！？]+|[.!?]+(?=\s|$))")
_ABBREV_BEFORE_DOT_RE = re.compile(r"(?:^|\b)(?:e\.g|i\.e|etc|vs)$", re.IGNORECASE)
_CJK_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_TRAILING_PUNCT_RE = re.compile(r"[\s:：.。]+$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_DANGLING_FILLER_WORDS = frozenset({
    "running",
    "executing",
    "checking",
    "reading",
    "writing",
    "editing",
    "testing",
    "working",
    "looking",
    "trying",
    "using",
    "doing",
    "starting",
    "continuing",
    "finishing",
    "processing",
    "handling",
    "preparing",
    "fetching",
    "scanning",
    "analyzing",
    "inspecting",
    "verifying",
    "reviewing",
    "updating",
    "loading",
    "searching",
    "building",
    "fixing",
    "now",
    "next",
    "then",
    "currently",
    "still",
    "also",
    "just",
    "here",
    "the",
    "a",
    "an",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "with",
    "from",
    "by",
    "via",
    "and",
    "or",
    "into",
    "onto",
})

_TRAILING_DANGLING_CONNECTORS = frozenset({
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "with",
    "from",
    "by",
    "via",
    "the",
    "a",
    "an",
    "and",
    "or",
    "into",
    "onto",
})


def _truncate_middle(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    if max_chars == 1:
        return value[:1]
    head = math.ceil((max_chars - 1) * 0.62)
    tail = math.floor((max_chars - 1) * 0.38)
    if tail <= 0:
        return f"{value[:head]}…"
    return f"{value[:head]}…{value[-tail:]}"


def _split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph on true sentence boundaries, preserving decimals and versions."""
    parts: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(paragraph):
        token = match.group(0)
        end = match.start()
        if token == "." and _ABBREV_BEFORE_DOT_RE.search(paragraph[start:end]):
            continue
        segment = paragraph[start:end].strip()
        if segment:
            parts.append(segment)
        start = match.end()
    tail = paragraph[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _strip_dangling_connectors(text: str) -> str:
    words = text.split()
    while words and words[-1].lower().strip(",;:") in _TRAILING_DANGLING_CONNECTORS:
        words.pop()
    return " ".join(words)


def _is_meaningful_direction(text: str, *, stripped_sensitive: bool) -> bool:
    if not text or not any(ch.isalnum() for ch in text):
        return False
    cjk_chars = _CJK_CHAR_RE.findall(text)
    if cjk_chars:
        non_punct_count = sum(1 for ch in text if ch.isalnum())
        return non_punct_count >= (3 if stripped_sensitive else 2)
    words = [word.strip(".,;:!?\"'()[]{}") for word in text.split()]
    words = [word for word in words if word]
    if not words:
        return False
    if stripped_sensitive:
        if len(words) < 2:
            return False
        if all(word.lower() in _DANGLING_FILLER_WORDS for word in words):
            return False
    return True


def sanitize_and_extract_direction(
    candidate: str,
    *,
    is_plan_step: bool,
    max_chars: int = MAX_DIRECTION_CHARS,
) -> str | None:
    """Sanitize a whole candidate note or plan step and extract one safe bounded direction."""
    if max_chars < 1:
        return None
    if _CONTROL_CHAR_RE.search(candidate):
        return None
    raw_limit = MAX_RAW_PLAN_STEP_CHARS if is_plan_step else MAX_RAW_NOTE_CHARS
    if len(candidate) > raw_limit or not candidate.strip():
        return None

    text = _THINK_BLOCK_RE.sub(" ", candidate)
    if _UNCLOSED_THINK_RE.search(text):
        return None
    text = _ORPHAN_CLOSE_THINK_RE.sub(" ", text)

    if len(_FENCE_BACKTICK_RE.findall(text)) % 2 != 0:
        return None
    if len(_FENCE_TILDE_RE.findall(text)) % 2 != 0:
        return None

    stripped_sensitive = False

    def _omit(pattern: re.Pattern[str], source: str, repl: str = " ") -> str:
        nonlocal stripped_sensitive
        updated, count = pattern.subn(repl, source)
        if count:
            stripped_sensitive = True
        return updated

    text = _omit(_FENCE_BACKTICK_BLOCK_RE, text)
    text = _omit(_FENCE_TILDE_BLOCK_RE, text)

    if text.count("`") % 2 != 0:
        return None
    text = _omit(_INLINE_CODE_RE, text)
    text = _omit(_SHELL_PROMPT_LINE_RE, text)
    text = _omit(_PEM_BLOCK_RE, text)
    text = _omit(_IMAGE_MD_RE, text)
    text = _LINK_MD_RE.sub(r"\1", text)
    text = _omit(_URL_RE, text)
    text = _omit(_BEARER_BASIC_RE, text)
    text = _omit(_QUERY_SECRET_RE, text)
    text = _omit(_CLI_SECRET_FLAG_RE, text)
    text = _omit(_ENV_SECRET_RE, text, r"\1 ")
    text = _omit(_HEADER_SECRET_RE, text)
    text = _omit(_TOKEN_PREFIX_RE, text)

    text = _HOME_MAC_RE.sub("~", text)
    text = _HOME_LINUX_RE.sub("~", text)
    text = _HOME_WIN_RE.sub("~", text)
    text = _TMP_PRIVATE_RE.sub("/tmp/…", text)
    text = _TMP_RE.sub("/tmp/…", text)
    text = _VAR_FOLDERS_RE.sub("/var/folders/…", text)
    text = _TOOL_RESULTS_RE.sub("/.kohaku/tool-results/…", text)

    text = _MD_LINE_PREFIX_RE.sub("", text)
    text = _MD_EMPHASIS_RE.sub("", text)
    text = text.strip()
    if not text:
        return None

    if is_plan_step:
        extracted = " ".join(text.split())
    else:
        paragraphs = [
            " ".join(part.split())
            for part in _PARAGRAPH_SPLIT_RE.split(text)
            if part.strip()
        ]
        if not paragraphs:
            return None
        sentences = _split_sentences(paragraphs[-1])
        if not sentences:
            return None
        extracted = sentences[-1]

    extracted = _TRAILING_PUNCT_RE.sub("", extracted).strip()
    while extracted.endswith("…") and not extracted.endswith("/…"):
        extracted = extracted[:-1].rstrip()
    extracted = _TRAILING_PUNCT_RE.sub("", extracted).strip()
    if len(extracted) >= 2 and extracted[0] == extracted[-1] and extracted[0] in {"'", '"'}:
        extracted = extracted[1:-1].strip()
    if stripped_sensitive:
        extracted = _strip_dangling_connectors(extracted)
    if not _is_meaningful_direction(extracted, stripped_sensitive=stripped_sensitive):
        return None
    return _truncate_middle(extracted, max_chars)


@dataclass(frozen=True, slots=True)
class RunDirectionOrigin:
    """Full source + run identity binding one active direction slot."""

    store_identity: str
    session_key: str
    incarnation: str
    generation: int
    turn_id: str | None
    run_id: str

    def is_valid(self) -> bool:
        return (
            bool(self.store_identity)
            and bool(self.session_key)
            and bool(self.incarnation)
            and type(self.generation) is int
            and self.generation >= 0
            and bool(self.run_id)
        )


@dataclass(frozen=True, slots=True)
class RunDirectionSnapshot:
    """Immutable projection of the tracked direction and sequence for one run."""

    origin: RunDirectionOrigin
    working_direction: str | None
    sequence: int
    plan_step: str | None = None
    note_direction: str | None = None


@dataclass(slots=True)
class _DirectionEntry:
    origin: RunDirectionOrigin
    sequence: int = 0
    plan_step: str | None = None
    note_direction: str | None = None
    working_direction: str | None = None

    def recompute(self) -> str | None:
        self.working_direction = (
            self.plan_step if self.plan_step is not None else self.note_direction
        )
        return self.working_direction

    def snapshot(self) -> RunDirectionSnapshot:
        return RunDirectionSnapshot(
            origin=self.origin,
            working_direction=self.working_direction,
            sequence=self.sequence,
            plan_step=self.plan_step,
            note_direction=self.note_direction,
        )


class RunDirectionTracker:
    """Origin-bound in-memory tracker for one active working direction per session."""

    def __init__(self) -> None:
        self._entries: dict[str, _DirectionEntry] = {}
        self._retired_runs: set[tuple[str, str]] = set()
        self._retired_order: deque[tuple[str, str]] = deque()

    def _mark_retired(self, session_key: str, run_id: str) -> None:
        token = (session_key, run_id)
        if token in self._retired_runs:
            return
        self._retired_runs.add(token)
        self._retired_order.append(token)
        while len(self._retired_order) > _MAX_RETIRED_RUNS:
            evicted = self._retired_order.popleft()
            self._retired_runs.discard(evicted)

    def _is_retired(self, origin: RunDirectionOrigin) -> bool:
        return (origin.session_key, origin.run_id) in self._retired_runs

    def register_run(
        self,
        origin: RunDirectionOrigin,
        *,
        initial_plan_items: Sequence[Mapping[str, str]] | None = None,
    ) -> bool:
        """Bind one run origin to *origin.session_key*, retiring any prior run there."""
        if not origin.is_valid() or self._is_retired(origin):
            return False
        current = self._entries.get(origin.session_key)
        if current is not None:
            if current.origin == origin:
                return True
            self._mark_retired(current.origin.session_key, current.origin.run_id)
        plan_step = _extract_plan_step(initial_plan_items) if initial_plan_items else None
        entry = _DirectionEntry(
            origin=origin,
            sequence=0,
            plan_step=plan_step,
            note_direction=None,
            working_direction=plan_step,
        )
        self._entries[origin.session_key] = entry
        return True

    def snapshot(
        self,
        session_key: str,
        *,
        expected_origin: RunDirectionOrigin | None = None,
    ) -> RunDirectionSnapshot | None:
        entry = self._entries.get(session_key)
        if entry is None:
            return None
        if expected_origin is not None and entry.origin != expected_origin:
            return None
        return entry.snapshot()

    def observe_note(
        self,
        origin: RunDirectionOrigin,
        candidate: str,
        *,
        sequence: int | None = None,
    ) -> tuple[bool, RunDirectionSnapshot | None]:
        """Record a completed public pre-tool note for the active matching origin."""
        entry = self._validated_entry(origin, sequence=sequence)
        if entry is None:
            return False, None
        previous = entry.working_direction
        entry.note_direction = sanitize_and_extract_direction(
            candidate, is_plan_step=False,
        )
        entry.sequence = entry.sequence + 1 if sequence is None else sequence
        current = entry.recompute()
        return current != previous, entry.snapshot()

    def observe_plan(
        self,
        origin: RunDirectionOrigin,
        items: Sequence[Mapping[str, str]],
        *,
        sequence: int | None = None,
    ) -> tuple[bool, RunDirectionSnapshot | None]:
        """Record a committed plan update or clear (`items=[]`) for the active matching origin."""
        entry = self._validated_entry(origin, sequence=sequence)
        if entry is None:
            return False, None
        previous = entry.working_direction
        entry.plan_step = _extract_plan_step(items)
        entry.sequence = entry.sequence + 1 if sequence is None else sequence
        current = entry.recompute()
        return current != previous, entry.snapshot()

    def clear_plan(
        self,
        origin: RunDirectionOrigin,
        *,
        sequence: int | None = None,
    ) -> tuple[bool, RunDirectionSnapshot | None]:
        return self.observe_plan(origin, (), sequence=sequence)

    def retire_run(
        self,
        session_key: str,
        *,
        run_id: str | None = None,
        origin: RunDirectionOrigin | None = None,
    ) -> bool:
        """Retire a settled, unregistered, or replaced run."""
        if origin is not None:
            self._mark_retired(origin.session_key, origin.run_id)
            entry = self._entries.get(session_key)
            if entry is not None and entry.origin == origin:
                self._entries.pop(session_key, None)
                return True
            return False
        if run_id is not None:
            self._mark_retired(session_key, run_id)
            entry = self._entries.get(session_key)
            if entry is not None and entry.origin.run_id == run_id:
                self._entries.pop(session_key, None)
                return True
            return False
        return self.retire_session(session_key)

    def retire_session(self, session_key: str) -> bool:
        """Retire any active direction entry for *session_key* (e.g. reset or delete)."""
        entry = self._entries.pop(session_key, None)
        if entry is None:
            return False
        self._mark_retired(entry.origin.session_key, entry.origin.run_id)
        return True

    def _validated_entry(
        self,
        origin: RunDirectionOrigin,
        *,
        sequence: int | None,
    ) -> _DirectionEntry | None:
        if not origin.is_valid() or self._is_retired(origin):
            return None
        entry = self._entries.get(origin.session_key)
        if entry is None or entry.origin != origin:
            return None
        if sequence is not None:
            if type(sequence) is not int or sequence <= entry.sequence:
                return None
        return entry


def _extract_plan_step(items: Sequence[Mapping[str, str]]) -> str | None:
    for item in items:
        if item.get("status") == "in_progress":
            step = item.get("step")
            if isinstance(step, str):
                return sanitize_and_extract_direction(step, is_plan_step=True)
            return None
    return None
