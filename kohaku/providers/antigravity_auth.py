"""CLI discovery, authentication status, login/logout, and model catalog for Antigravity."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from kohaku.providers.registry import ProviderModelSpec

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_SIGNED_IN_RE = re.compile(r"Signed in as\s+([^\s(]+)")
_URL_RE = re.compile(r"https://[^\s\"'<>]+")
_EFFORT_SUFFIX_RE = re.compile(r"^(?P<base>.+)-(?P<effort>none|low|medium|high|xhigh|max)$")
_EFFORT_LABEL_RE = re.compile(r"\s+\((?:None|Low|Medium|High|XHigh|Max)\)\s*$", re.IGNORECASE)
_MODEL_LINE_RE = re.compile(r"^(?P<slug>[a-zA-Z0-9][a-zA-Z0-9._-]*)\s+(?P<label>.+?)\s*$")
_EFFORT_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3, "xhigh": 4, "max": 5}

INSTALL_HINT = "Install Antigravity CLI: curl -fsSL https://antigravity.google/cli/install.sh | bash"
_LOGIN_FLOW_TIMEOUT_S = 300.0
_QUOTA_CACHE_TTL_S = 60.0
_QUOTA_UNCONFIGURED_TTL_S = 15.0
_WINDOW_ORDER = {"5h": 0, "weekly": 1}
_quota_lock = threading.Lock()
_quota_cache_key = ""
_quota_cache_value: dict[str, Any] | None = None
_quota_cache_expires_at = 0.0
_CANDIDATE_DIRS = (
    ".local/bin",
    ".gemini/antigravity/bin",
    ".antigravity/bin",
)


@dataclass(frozen=True, slots=True)
class AntigravityAuthStatus:
    """Observed installation and Google OAuth sign-in state for ``agy``."""

    installed: bool
    configured: bool
    account: str | None = None
    cli_path: str | None = None
    detail: str | None = None


@dataclass
class AntigravityLoginFlow:
    """Tracks one in-progress ``agy login`` subprocess for ``WebUIOAuthFlowRegistry``."""

    proc: subprocess.Popen[str]
    no_browser: bool
    authorize_url: str = ""
    cli_path: str = ""
    started_at: float = field(default_factory=time.monotonic)
    timeout_s: float = _LOGIN_FLOW_TIMEOUT_S
    code_submitted: bool = False
    cancelled: bool = False
    output_chunks: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def expired(self) -> bool:
        return self.cancelled or (time.monotonic() - self.started_at) >= self.timeout_s

    @property
    def remaining_seconds(self) -> int:
        if self.cancelled:
            return 0
        return max(0, int(self.timeout_s - (time.monotonic() - self.started_at)))

    def cancel(self) -> None:
        with self._lock:
            self.cancelled = True
            proc = self.proc
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass

    def record_output_line(self, line: str) -> None:
        with self._lock:
            self.output_chunks.append(line)
            if not self.authorize_url:
                url_match = _URL_RE.search(line)
                if url_match is not None:
                    self.authorize_url = url_match.group(0)

    def has_authorize_url(self) -> bool:
        with self._lock:
            return bool(self.authorize_url)

    def claim_code_submission(self) -> bool:
        with self._lock:
            if self.code_submitted:
                return False
            self.code_submitted = True
            return True

    def output_summary(self) -> str:
        with self._lock:
            return _strip_ansi("".join(self.output_chunks)).strip()

    def close(self) -> None:
        self.cancel()


def find_agy_binary(cli_path: str | None = None) -> str | None:
    """Locate an executable ``agy`` binary without modifying the environment."""
    candidates: list[str] = []
    if cli_path and cli_path.strip():
        expanded = os.path.expanduser(cli_path.strip())
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
        return None
    on_path = shutil.which("agy")
    if on_path:
        candidates.append(on_path)
    home = Path.home()
    for rel in _CANDIDATE_DIRS:
        candidate = home / rel / "agy"
        candidates.append(str(candidate))
    for path in candidates:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def _strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE_RE.sub("", text)


def split_antigravity_model(model: str) -> tuple[str, str | None]:
    """Strip ``antigravity/`` prefix and optional effort suffix into ``(base_slug, effort)``."""
    cleaned = model.strip()
    if cleaned.startswith("antigravity/"):
        cleaned = cleaned[len("antigravity/") :]
    match = _EFFORT_SUFFIX_RE.match(cleaned)
    if match is None:
        return cleaned, None
    return match.group("base"), match.group("effort").lower()


def _default_context_window(base_slug: str) -> int:
    lower = base_slug.lower()
    if lower.startswith("claude-"):
        return 200_000
    return 1_048_576


def parse_agy_models_output(output: str) -> list[ProviderModelSpec]:
    """Parse ``agy models`` stdout into grouped base models with effort variants as aliases."""
    stripped = _strip_ansi(output)
    order: list[str] = []
    labels: dict[str, str] = {}
    efforts: dict[str, list[str]] = {}
    aliases: dict[str, list[str]] = {}

    for raw_line in stripped.splitlines():
        segment = raw_line.split("\r")[-1].strip()
        if not segment or segment.lower().startswith("fetching "):
            continue
        match = _MODEL_LINE_RE.match(segment)
        if match is None:
            continue
        slug = match.group("slug")
        label = match.group("label").strip()
        if not slug or not label or slug.lower() in {"error", "warning", "usage"}:
            continue
        base_slug, effort = split_antigravity_model(slug)
        if base_slug not in labels:
            order.append(base_slug)
            clean_label = _EFFORT_LABEL_RE.sub("", label).strip() if effort else label
            labels[base_slug] = clean_label or base_slug
            efforts[base_slug] = []
            aliases[base_slug] = []
        if effort is not None:
            if effort not in efforts[base_slug]:
                efforts[base_slug].append(effort)
            if slug not in aliases[base_slug]:
                aliases[base_slug].append(slug)

    specs: list[ProviderModelSpec] = []
    for base_slug in order:
        sorted_efforts = tuple(
            sorted(efforts[base_slug], key=lambda level: _EFFORT_ORDER.get(level, 99))
        )
        model_id = f"antigravity/{base_slug}"
        model_aliases = tuple(
            dict.fromkeys(
                (
                    base_slug,
                    *aliases[base_slug],
                    *(f"antigravity/{alias}" for alias in aliases[base_slug]),
                )
            )
        )
        specs.append(
            ProviderModelSpec(
                id=model_id,
                label=labels[base_slug],
                owned_by="Google Antigravity",
                context_window=_default_context_window(base_slug),
                reasoning_efforts=sorted_efforts,
                aliases=model_aliases,
            )
        )
    return specs


def get_antigravity_auth_status(cli_path: str | None = None) -> AntigravityAuthStatus:
    """Inspect ``agy`` presence and cached Google OAuth session status."""
    binary = find_agy_binary(cli_path)
    if binary is None:
        return AntigravityAuthStatus(
            installed=False,
            configured=False,
            account=None,
            cli_path=None,
            detail=INSTALL_HINT,
        )
    try:
        proc = subprocess.run(
            [binary, "login", "--status"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return AntigravityAuthStatus(
            installed=True,
            configured=False,
            account=None,
            cli_path=binary,
            detail=f"Unable to check Antigravity login status ({type(exc).__name__}).",
        )
    combined = f"{proc.stdout}\n{proc.stderr}"
    account_match = _SIGNED_IN_RE.search(combined)
    account = account_match.group(1) if account_match is not None else None
    configured = proc.returncode == 0
    return AntigravityAuthStatus(
        installed=True,
        configured=configured,
        account=account,
        cli_path=binary,
        detail=None if configured else "Sign in with Google Antigravity.",
    )


def start_antigravity_login(
    *,
    no_browser: bool = False,
    cli_path: str | None = None,
    timeout_s: float = _LOGIN_FLOW_TIMEOUT_S,
) -> AntigravityLoginFlow:
    """Start an ``agy login`` subprocess (browser or ``--no-browser`` code flow)."""
    binary = find_agy_binary(cli_path)
    if binary is None:
        raise RuntimeError(INSTALL_HINT)
    args = [binary, "login", "--no-browser"] if no_browser else [binary, "login"]
    proc = subprocess.Popen(
        args,
        stdin=subprocess.PIPE if no_browser else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    flow = AntigravityLoginFlow(
        proc=proc,
        no_browser=no_browser,
        cli_path=binary,
        timeout_s=timeout_s,
    )

    def _drain_output() -> None:
        stdout = proc.stdout
        if stdout is None:
            return
        try:
            for line in stdout:
                flow.record_output_line(line)
        except (OSError, ValueError):
            pass

    reader = threading.Thread(target=_drain_output, name="agy-login-reader", daemon=True)
    reader.start()

    if no_browser:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if flow.has_authorize_url():
                break
            if proc.poll() is not None:
                break
            time.sleep(0.1)
    return flow


def complete_antigravity_login(
    flow: AntigravityLoginFlow,
    authorization_response: str | None = None,
) -> SimpleNamespace | None:
    """Poll or finish an in-progress ``agy login`` flow."""
    if flow.cancelled:
        raise RuntimeError("Antigravity sign-in was cancelled.")
    if flow.no_browser and authorization_response and authorization_response.strip():
        claimed = flow.claim_code_submission()
        if claimed and flow.proc.stdin is not None:
            try:
                flow.proc.stdin.write(authorization_response.strip() + "\n")
                flow.proc.stdin.flush()
                flow.proc.stdin.close()
            except OSError as exc:
                raise RuntimeError("Failed to submit Antigravity authorization code.") from exc
            try:
                flow.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                return None

    code = flow.proc.poll()
    if code is None:
        return None
    if code != 0:
        summary = flow.output_summary()
        detail = summary.splitlines()[-1][:200] if summary else f"exit code {code}"
        raise RuntimeError(f"Antigravity login failed: {detail}")
    status = get_antigravity_auth_status(flow.cli_path or None)
    if not status.configured:
        raise RuntimeError("Antigravity login completed without an active session.")
    invalidate_antigravity_quota_cache()
    return SimpleNamespace(access="antigravity-oauth", account=status.account)


def logout_antigravity(cli_path: str | None = None) -> None:
    """Sign out of ``agy`` and clear saved local credentials."""
    invalidate_antigravity_quota_cache()
    binary = find_agy_binary(cli_path)
    if binary is None:
        return
    subprocess.run(
        [binary, "logout"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )


def invalidate_antigravity_quota_cache() -> None:
    """Drop any cached Antigravity quota snapshot."""
    global _quota_cache_key, _quota_cache_value, _quota_cache_expires_at
    with _quota_lock:
        _quota_cache_key = ""
        _quota_cache_value = None
        _quota_cache_expires_at = 0.0


def _bucket_label(window: str, fallback: str) -> str:
    if window == "5h":
        return "5h"
    if window == "weekly":
        return "Weekly"
    return fallback


def parse_agy_usage_output(
    raw_json: str,
    *,
    account: str | None = None,
    fetched_at: float | None = None,
) -> dict[str, Any] | None:
    """Parse ``agy usage --json`` output into a normalized provider quota dict."""
    try:
        parsed: object = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    command = cast(dict[object, object], parsed).get("command")
    if not isinstance(command, dict):
        return None
    data = cast(dict[object, object], command).get("data")
    if not isinstance(data, dict):
        return None
    raw_groups = cast(dict[object, object], data).get("groups")
    if not isinstance(raw_groups, list):
        return None

    parsed_groups: list[dict[str, Any]] = []
    for raw_group in cast(list[object], raw_groups):
        if not isinstance(raw_group, dict):
            continue
        group_map = cast(dict[object, object], raw_group)
        group_name = group_map.get("name")
        raw_buckets = group_map.get("buckets")
        if not isinstance(group_name, str) or not group_name.strip() or not isinstance(raw_buckets, list):
            continue
        parsed_buckets: list[dict[str, Any]] = []
        for raw_bucket in cast(list[object], raw_buckets):
            if not isinstance(raw_bucket, dict):
                continue
            b = cast(dict[object, object], raw_bucket)
            bucket_id = b.get("id")
            window = b.get("window")
            bucket_name = b.get("name")
            if not isinstance(bucket_id, str) or not bucket_id:
                continue
            window_str = window.strip().lower() if isinstance(window, str) else ""
            name_str = bucket_name.strip() if isinstance(bucket_name, str) else bucket_id
            raw_fraction = b.get("remaining_fraction")
            fraction = (
                float(raw_fraction)
                if isinstance(raw_fraction, (int, float)) and not isinstance(raw_fraction, bool)
                else 0.0
            )
            clamped = max(0.0, min(1.0, fraction))
            raw_reset = b.get("reset_time")
            reset_time = raw_reset.strip() if isinstance(raw_reset, str) and raw_reset.strip() else None
            parsed_buckets.append(
                {
                    "id": bucket_id,
                    "window": window_str,
                    "label": _bucket_label(window_str, name_str),
                    "name": name_str,
                    "remaining_fraction": clamped,
                    "remaining_percent": int(round(clamped * 100)),
                    "reset_time": reset_time,
                    "disabled": bool(b.get("disabled", False)),
                }
            )
        if not parsed_buckets:
            continue
        parsed_buckets.sort(key=lambda item: _WINDOW_ORDER.get(str(item["window"]), 2))
        parsed_groups.append({"name": group_name.strip(), "buckets": parsed_buckets})

    if not parsed_groups:
        return None
    return {
        "provider": "antigravity",
        "label": "Google Antigravity",
        "account": account,
        "fetched_at": fetched_at if fetched_at is not None else time.time(),
        "groups": parsed_groups,
    }


def fetch_antigravity_quota(
    *,
    cli_path: str | None = None,
    force_refresh: bool = False,
) -> dict[str, Any] | None:
    """Return cached live subscription quota from ``agy usage --json``, or ``None``."""
    global _quota_cache_key, _quota_cache_value, _quota_cache_expires_at
    cache_key = (cli_path or "").strip()
    now = time.monotonic()
    stale_value: dict[str, Any] | None = None
    with _quota_lock:
        if _quota_cache_key == cache_key:
            stale_value = deepcopy(_quota_cache_value)
            if not force_refresh and now < _quota_cache_expires_at:
                return deepcopy(_quota_cache_value)

    status = get_antigravity_auth_status(cli_path)
    if not status.installed or not status.configured or not status.cli_path:
        with _quota_lock:
            _quota_cache_key = cache_key
            _quota_cache_value = None
            _quota_cache_expires_at = time.monotonic() + _QUOTA_UNCONFIGURED_TTL_S
        return None

    try:
        proc = subprocess.run(
            [status.cli_path, "usage", "--json"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return stale_value

    if proc.returncode != 0:
        return stale_value
    parsed = parse_agy_usage_output(proc.stdout, account=status.account)
    if parsed is None:
        return stale_value

    with _quota_lock:
        _quota_cache_key = cache_key
        _quota_cache_value = deepcopy(parsed)
        _quota_cache_expires_at = time.monotonic() + _QUOTA_CACHE_TTL_S
    return parsed


def fetch_antigravity_models(cli_path: str | None = None) -> list[ProviderModelSpec]:
    """Query ``agy models`` for the currently signed-in Antigravity subscription."""
    binary = find_agy_binary(cli_path)
    if binary is None:
        raise RuntimeError(INSTALL_HINT)
    proc = subprocess.run(
        [binary, "models"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    if proc.returncode != 0:
        detail = _strip_ansi(proc.stderr or proc.stdout).strip()[:200]
        raise RuntimeError(detail or f"agy models exited with status {proc.returncode}")
    models = parse_agy_models_output(proc.stdout)
    if not models:
        raise RuntimeError("agy models returned no available models")
    return models
