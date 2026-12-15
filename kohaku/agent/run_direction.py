"""Safe working-direction extraction and origin-bound tracking for live runs."""

from __future__ import annotations

import math
import re
import unicodedata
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

# --- Fail-closed sensitive-content detection ----------------------------------------------
# Any match below makes the whole candidate unsafe: the direction becomes unavailable
# (None) instead of emitting a partially redacted remainder, which can still leak
# fragments of a secret or a command.

_URL_USERINFO_RE = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/?#@]+@", re.IGNORECASE)
_BARE_USERINFO_RE = re.compile(
    r"(?<![\w:/.%+-])[\w.%+-]+:[^\s:@/]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*",
)
_EXTRA_TOKEN_PREFIX_RE = re.compile(
    r"(?:\b(?:glpat|gldt|glrt|glsoat)-[A-Za-z0-9_-]{12,}"
    r"|\bnpm_[A-Za-z0-9]{16,}"
    r"|\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{8,}"
    r"|\bsk-[A-Za-z0-9_-]{8,}"
    r"|\bxox[abprs]-[A-Za-z0-9-]{6,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{8,}"
    r"|\bgithub_pat_[A-Za-z0-9_]{8,}"
    r"|\b(?:AKIA|ASIA|AGPA|AIDA|AROA)[A-Z0-9]{12,}"
    r"|\beyJ[A-Za-z0-9_-]{4,}\.eyJ[A-Za-z0-9_-]{4,})"
)
_WEBHOOK_PATH_RE = re.compile(
    r"(?:hooks\.slack\.com/(?:services|workflows|triggers)/"
    r"|discord(?:app)?\.com/api/webhooks/"
    r"|\.webhook\.office\.com/)\S*",
    re.IGNORECASE,
)
_EXTRA_QUERY_SECRET_RE = re.compile(
    r"[?&](?:x-amz-[a-z-]+|x-goog-[a-z-]+|client_?secret|code|session_?id|sid|jwt)=[^\s&#]+",
    re.IGNORECASE,
)
_HTTP_HEADER_SECRET_RE = re.compile(
    r"\b(?:proxy-)?authorization\s*:|\bx-[a-z-]*(?:api-?key|token|auth|secret|signature)[a-z-]*\s*:"
    r"|\b(?:set-)?cookie\s*:\s*\S",
    re.IGNORECASE,
)
_PRIVATE_KEY_MARKER_RE = re.compile(r"-----BEGIN|\bPRIVATE KEY-----|\bssh-(?:rsa|ed25519)\s+AAAA")
_AUTH_SCHEME_RE = re.compile(r"\b(?:Bearer|Basic|Token)\s+[\"']?([A-Za-z0-9._~+/=-]{8,})", re.IGNORECASE)

_CRED_WORD = (
    r"(?:pass(?:word|wd|phrase)|pwd|client[\s_-]?secret|secret(?:[\s_-]?(?:access[\s_-]?)?key)?"
    r"|(?:api|access|auth|refresh|bearer|session|private|signing|encryption)[\s_-]?(?:key|token)"
    r"|apikey|token|credentials?|creds)"
)
_CRED_ASSIGN_RE = re.compile(rf"\b{_CRED_WORD}\b[\"']?\s*(?:[:=]|=>)\s*\S", re.IGNORECASE)
_CRED_WORD_RE = re.compile(rf"\b{_CRED_WORD}\b", re.IGNORECASE)
_CRED_WINDOW_WORDS = 6
_CRED_IS_CONNECTORS = frozenset({"is", "was", "are", "were", "equals", "=", ":"})
_CRED_AS_CONNECTORS = frozenset({"as", "to", "into", "with", "using"})
# Words that commonly follow "the token is ..." without revealing a value.
_CRED_STATE_WORDS = frozenset({
    "a", "an", "the", "not", "no", "now", "still", "already", "being", "also",
    "valid", "invalid", "expired", "expiring", "missing", "absent", "present", "set", "unset",
    "empty", "correct", "incorrect", "wrong", "right", "required", "optional", "needed",
    "configured", "stored", "saved", "cached", "rotated", "revoked", "redacted", "hidden",
    "masked", "encrypted", "used", "unused", "available", "unavailable", "accepted",
    "rejected", "denied", "ok", "okay", "fine", "good", "bad", "too", "in", "on", "at", "from",
    "for", "to", "under", "inside", "outside", "only", "never", "always", "probably", "likely",
    "loaded", "read", "provided", "supplied", "generated", "refreshed", "renewed", "scoped",
    "limited", "restricted", "safe", "unsafe", "leaked", "exposed", "compromised", "out",
    "pending", "ready", "working", "broken", "stale", "fresh", "new", "old",
})

_BLOB_RUN_RE = re.compile(r"[A-Za-z0-9+/=_-]{32,}")
_HEX_RUN_RE = re.compile(r"\b[0-9a-fA-F]{32,}\b")
_AWS_SECRET_RE = re.compile(r"(?<![A-Za-z0-9/+=])[A-Za-z0-9/+]{40}(?![A-Za-z0-9/+=])")

# Command heuristic: flag text that *looks like* a shell/inline command, i.e. a command
# word followed by flags, a target, or code — not ordinary English such as "run the tests"
# or "install the update". Each entry anchors on syntax prose rarely uses (a leading "-"
# flag, "-c"/"-e" code switches, "pip install <pkg>", pipes into a shell, chained "&&",
# command substitution, or language-level process APIs).
_COMMAND_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\brm\s+-{1,2}[A-Za-z]"),
    re.compile(r"\b(?:sudo|doas)\s+\S", re.IGNORECASE),
    re.compile(r"\b(?:curl|wget|httpie|http)\s+(?:-{1,2}[A-Za-z]|[\"']?https?://)", re.IGNORECASE),
    re.compile(
        r"\b(?:python[23]?(?:\.\d+)?|node|deno|bun|ruby|perl|php|bash|sh|zsh|ksh|dash|fish"
        r"|pwsh|powershell|osascript)\s+-{1,2}(?:c|e|m|command|eval|exec)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:bash|sh|zsh|python[23]?|node|ruby|perl)\s+[\w./~-]+\.(?:sh|py|js|mjs|rb|pl)\b"),
    re.compile(r"\bch(?:mod|own|grp)\s+(?:-\w+\s+)?\S"),
    re.compile(r"\bgit\s+push\b[^\n.;]*?(?:--force\b|--force-with-lease\b|\s-f\b|\s\+\S)"),
    re.compile(r"\bgit\s+(?:reset\s+--hard|clean\s+-\w|checkout\s+--\s|branch\s+-D\b)"),
    re.compile(r"\bgit\s+[a-z][a-z-]*\s+-{1,2}[A-Za-z]"),
    re.compile(r"\b(?:kill|pkill|killall)\s+-\w+"),
    re.compile(r"\b(?:pip[23]?|pipx|uv\s+pip|poetry|conda|brew|apt(?:-get)?|yum|dnf|gem|cargo)"
               r"\s+(?:install|uninstall|remove|add)\s+\S"),
    re.compile(r"\b(?:npm|pnpm|yarn|bun)\s+(?:install|i|add|remove|uninstall|ci|run|exec|x"
               r"|publish|link)\b"),
    re.compile(r"\b(?:npx|bunx|pnpx)\s+\S"),
    re.compile(r"\b(?:docker|podman)\s+(?:run|exec|rm|rmi|build|push|pull|compose|kill|stop|cp)\b"),
    re.compile(r"\bkubectl\s+[a-z]+"),
    re.compile(r"\b(?:eval|exec|execfile|compile|__import__)\s*\("),
    re.compile(r"\bos\.(?:system|popen|exec\w*|spawn\w*)\b|\bsubprocess\b|\bchild_process\b"),
    re.compile(r"\|\s*(?:sudo\s+)?(?:ba|z|k|da|fi)?sh\b|\|\s*(?:python[23]?|node|perl|ruby)\b"),
    re.compile(r"\S\s*&&\s*\S|\$\([^)]*\)|\$\{[A-Za-z_]"),
    re.compile(r"\b(?:export|setx)\s+[A-Za-z_][A-Za-z0-9_]*="),
    re.compile(r"\bdd\s+if=|\bmkfs(?:\.\w+)?\s|:\(\)\s*\{|>\s*/dev/(?:sd|disk|nvme)"),
    re.compile(r"\b(?:nc|ncat|netcat|ssh|scp|rsync)\s+(?:-\w|\S+@\S)"),
    re.compile(r"\$[A-Z_][A-Z0-9_]{2,}\b"),
    re.compile(r"(?:^|[\s;:(])\$\s+[a-z][\w.-]*(?:\s|$)", re.MULTILINE),
    re.compile(
        r"\b(?:ls|cat|grep|rg|find|sed|awk|tar|unzip|zip|mv|cp|ln|mkdir|touch|head|tail|xargs"
        r"|make|go|cargo|pytest|ruff|uv|uvx|psql|mysql|sqlite3|ssh-keygen|openssl|gpg"
        r"|systemctl|launchctl|crontab|truncate|shred)\s+-{1,2}[A-Za-z]"
    ),
)

_INLINE_CODE_SAFE_RE = re.compile(r"[\w.~/-]{1,80}")
_FORMAT_CHAR_RE = re.compile(r"[\u00ad\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")

_SENSITIVE_RES: tuple[re.Pattern[str], ...] = (
    _PEM_BLOCK_RE,
    _PRIVATE_KEY_MARKER_RE,
    _URL_USERINFO_RE,
    _BARE_USERINFO_RE,
    _TOKEN_PREFIX_RE,
    _EXTRA_TOKEN_PREFIX_RE,
    _WEBHOOK_PATH_RE,
    _QUERY_SECRET_RE,
    _EXTRA_QUERY_SECRET_RE,
    _CLI_SECRET_FLAG_RE,
    _ENV_SECRET_RE,
    _HEADER_SECRET_RE,
    _HTTP_HEADER_SECRET_RE,
    _CRED_ASSIGN_RE,
    _HEX_RUN_RE,
)


class _UnsafeDirectionError(Exception):
    """Internal signal that a candidate must be rejected mid-substitution."""


def _looks_like_secret_value(value: str) -> bool:
    """Heuristic for an opaque credential value (not an English word or a plain number)."""
    value = value.strip("\"'.,;:!?)]}")
    if len(value) < 6:
        return False
    has_alpha = any(ch.isalpha() for ch in value)
    has_digit = any(ch.isdigit() for ch in value)
    if has_alpha and has_digit:
        return True
    if len(value) >= 12 and any(ch.isupper() for ch in value[1:]) and any(
        ch.islower() for ch in value
    ):
        return True
    return len(value) >= 24 and has_alpha


def _credential_value_follows(rest: str) -> bool:
    """Inspect the words after a credential keyword ("the password for prod is hunter2")."""
    words = [word.strip("\"'.,;!?()[]{}") for word in rest.split()[:_CRED_WINDOW_WORDS]]
    words = [word for word in words if word]
    for index, word in enumerate(words):
        lowered = word.lower()
        nxt = words[index + 1] if index + 1 < len(words) else None
        if index == 0 and _looks_like_secret_value(word):
            return True
        if lowered in _CRED_IS_CONNECTORS and nxt is not None:
            if nxt.lower() not in _CRED_STATE_WORDS:
                return True
        if lowered in _CRED_AS_CONNECTORS and nxt is not None and _looks_like_secret_value(nxt):
            return True
    return False


def _is_secret_blob(run: str) -> bool:
    """True for long high-entropy-looking runs; False for slugs, identifiers, and paths."""
    segments = [seg for seg in re.split(r"[-_/.]", run) if seg]
    for seg in segments:
        has_upper = any(ch.isupper() for ch in seg)
        has_lower = any(ch.islower() for ch in seg)
        has_digit = any(ch.isdigit() for ch in seg)
        classes = has_upper + has_lower + has_digit
        if len(seg) >= 20 and has_digit and classes >= 2:
            return True
        if len(seg) >= 16 and classes == 3:
            return True
    return bool(("+" in run or run.endswith("=")) and any(ch.isdigit() for ch in run))


def _contains_sensitive(text: str) -> bool:
    """Return True if *text* contains any secret-like value or command-like text."""
    scan = _FORMAT_CHAR_RE.sub("", unicodedata.normalize("NFKC", text))
    if any(pattern.search(scan) for pattern in _SENSITIVE_RES):
        return True
    if any(pattern.search(scan) for pattern in _COMMAND_RES):
        return True
    for match in _AUTH_SCHEME_RE.finditer(scan):
        if _looks_like_secret_value(match.group(1)):
            return True
    for match in _CRED_WORD_RE.finditer(scan):
        if _credential_value_follows(scan[match.end():]):
            return True
    for match in _AWS_SECRET_RE.finditer(scan):
        candidate = match.group(0)
        if (
            any(ch.isupper() for ch in candidate)
            and any(ch.islower() for ch in candidate)
            and any(ch.isdigit() for ch in candidate)
        ):
            return True
    return any(_is_secret_blob(match.group(0)) for match in _BLOB_RUN_RE.finditer(scan))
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

    # Code blocks and shell prompt lines are commands by construction; a backtick parity
    # mismatch means the boundaries are unknown. All are unsafe, never partially stripped.
    if _FENCE_BACKTICK_BLOCK_RE.search(text) or _FENCE_TILDE_BLOCK_RE.search(text):
        return None
    if text.count("`") % 2 != 0 or _SHELL_PROMPT_LINE_RE.search(text):
        return None
    # Fail closed: any secret-like value or command-like text anywhere in the candidate
    # makes the whole direction unavailable instead of emitting a redacted remainder.
    if _contains_sensitive(text):
        return None

    stripped_content = False

    def _omit(pattern: re.Pattern[str], source: str) -> str:
        nonlocal stripped_content
        updated, count = pattern.subn(" ", source)
        if count:
            stripped_content = True
        return updated

    def _unwrap_inline_code(match: re.Match[str]) -> str:
        # Inline code is only kept when it is a bare identifier, file name, or path.
        inner = match.group(0)[1:-1].strip()
        if not _INLINE_CODE_SAFE_RE.fullmatch(inner):
            raise _UnsafeDirectionError
        return inner

    try:
        text = _INLINE_CODE_RE.sub(_unwrap_inline_code, text)
    except _UnsafeDirectionError:
        return None
    # Harmless formatting only: images and plain (already secret-screened) URLs are dropped,
    # link labels are kept.
    text = _omit(_IMAGE_MD_RE, text)
    text = _LINK_MD_RE.sub(r"\1", text)
    text = _omit(_URL_RE, text)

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
    if stripped_content:
        extracted = _strip_dangling_connectors(extracted)
    if not _is_meaningful_direction(extracted, stripped_sensitive=stripped_content):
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
