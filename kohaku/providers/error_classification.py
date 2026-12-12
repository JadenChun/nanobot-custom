"""Centralized orthogonal provider error classification.

Maps heterogeneous provider HTTP statuses, structured error codes/types, and
message patterns onto one canonical classification with independent policy flags
for same-provider retry, ``FallbackProvider`` failover, ``LegacyFallbackProvider``
quota/rate failover, ``PooledProvider`` credential rotation, and reactive
context-overflow recovery.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from kohaku.providers.base import LLMResponse

ErrorCategory = Literal[
    "context_overflow",
    "payload_too_large",
    "rate_limit",
    "overloaded",
    "server_error",
    "timeout",
    "connection",
    "quota_billing",
    "auth",
    "content_filter",
    "invalid_request",
    "empty_response",
    "unknown",
]

# Checked BEFORE overflow patterns so throttling/rate-limit notices that mention
# "tokens" are never misclassified as context-window overflows.
_OVERFLOW_EXCLUSION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:throttling error|service unavailable):", re.IGNORECASE),
    re.compile(r"rate[-_\s]?limit", re.IGNORECASE),
    re.compile(r"too many requests", re.IGNORECASE),
    re.compile(r"max[_ ]tokens must be less than", re.IGNORECASE),
    re.compile(r"too many tokens(?: per day)?, please wait", re.IGNORECASE),
)

_OVERFLOW_CODES: frozenset[str] = frozenset({
    "context_length_exceeded",
    "context_window_exceeded",
    "model_context_window_exceeded",
    "prompt_too_long",
    "input_too_long",
    "exceed_context_size_error",
    "1261",  # Zhipu GLM prompt length exceeded
})

_OVERFLOW_PATTERNS: tuple[re.Pattern[str], ...] = (
    # OpenAI / Codex / Azure / Copilot
    re.compile(r"context_length_exceeded", re.IGNORECASE),
    re.compile(r"model_context_window_exceeded", re.IGNORECASE),
    re.compile(r"your input exceeds the context window", re.IGNORECASE),
    re.compile(r"input exceeds the context window", re.IGNORECASE),
    re.compile(r"exceeds the context window", re.IGNORECASE),
    re.compile(r"(?:exceeds the )?maximum context length", re.IGNORECASE),
    re.compile(r"reduce the length of the messages", re.IGNORECASE),
    # Anthropic / Bedrock
    re.compile(r"prompt is too long", re.IGNORECASE),
    re.compile(r"input is too long for (?:the )?(?:requested|selected) model", re.IGNORECASE),
    re.compile(r"input is too long", re.IGNORECASE),
    re.compile(r"number of input tokens exceeds maximum length", re.IGNORECASE),
    re.compile(r"too many input tokens", re.IGNORECASE),
    re.compile(r"exceeds the maximum input token count", re.IGNORECASE),
    re.compile(r"input length and `max_tokens` exceed context", re.IGNORECASE),
    # llama.cpp / Strata / Local Manager / Ollama / vLLM / TGI / SGLang
    re.compile(r"exceed_context_size_error", re.IGNORECASE),
    re.compile(r"exceeds the available context size", re.IGNORECASE),
    re.compile(r"greater than the context length", re.IGNORECASE),
    re.compile(r"context window exceeded", re.IGNORECASE),
    re.compile(r"maximum prompt length is", re.IGNORECASE),
    # Zhipu / DashScope / Moonshot / DeepSeek / OpenRouter / Gemini / xAI / DeepInfra / Together
    re.compile(r"prompt (?:is )?(?:too long|exceeds max length|超长)", re.IGNORECASE),
    re.compile(r"range of input length should be", re.IGNORECASE),
    re.compile(r"exceeded model token limit", re.IGNORECASE),
    re.compile(r"input token count.*exceeds the maximum", re.IGNORECASE),
    re.compile(r"token count exceeds the maximum", re.IGNORECASE),
    re.compile(r"requested input length \d+ exceeds", re.IGNORECASE),
    re.compile(r"context window exceeds limit", re.IGNORECASE),
    re.compile(r"token limit exceeded", re.IGNORECASE),
)

_PAYLOAD_TOO_LARGE_MARKERS: tuple[str, ...] = (
    "payload too large",
    "request entity too large",
    "request_too_large",
)

_AUTHENTICATION_ERROR_KINDS: frozenset[str] = frozenset({
    "authentication",
    "auth",
    "permission",
})
_AUTHENTICATION_ERROR_TOKENS: tuple[str, ...] = (
    "authentication_error",
    "authentication error",
    "invalid_api_key",
    "invalid api key",
    "incorrect_api_key",
    "incorrect api key",
    "expired_api_key",
    "expired api key",
    "invalid credential",
    "expired credential",
    "credential has expired",
    "credentials have expired",
    "invalid_token",
    "invalid token",
    "expired_token",
    "expired token",
    "unauthorized",
    "permission_denied",
    "permission denied",
    "access_denied",
    "account_deactivated",
    "organization_deactivated",
    "not logged in",
)

_NON_RETRYABLE_QUOTA_TOKENS: frozenset[str] = frozenset({
    "insufficient_quota",
    "quota_exceeded",
    "quota_exhausted",
    "billing_hard_limit_reached",
    "insufficient_balance",
    "credit_balance_too_low",
    "billing_not_active",
    "payment_required",
})
_NON_RETRYABLE_QUOTA_TEXT_MARKERS: tuple[str, ...] = (
    "insufficient_quota",
    "insufficient quota",
    "quota exceeded",
    "quota exhausted",
    "billing hard limit",
    "billing_hard_limit_reached",
    "billing limit",
    "billing not active",
    "insufficient balance",
    "insufficient_balance",
    "credit balance too low",
    "payment required",
    "out of credits",
    "out of quota",
    "exceeded your current quota",
    "all api keys exhausted",
    "all configured api keys were rate-limited or out of quota",
)

_RETRYABLE_429_TOKENS: frozenset[str] = frozenset({
    "rate_limit_exceeded",
    "rate_limit_error",
    "too_many_requests",
    "request_limit_exceeded",
    "requests_limit_exceeded",
})
_OVERLOADED_TOKENS: frozenset[str] = frozenset({
    "overloaded_error",
    "overloaded",
    "service_unavailable",
})
_RATE_LIMIT_TEXT_MARKERS: tuple[str, ...] = (
    "rate limit",
    "rate_limit",
    "too many requests",
    "retry after",
    "try again in",
    "temporarily unavailable",
    "overloaded",
    "concurrency limit",
    "速率限制",
    "访问量过大",
)

_OVERLOADED_TEXT_MARKERS: tuple[str, ...] = (
    "overloaded",
    "high demand",
    "temporarily unavailable",
    "service unavailable",
)
_SERVER_ERROR_TEXT_MARKERS: tuple[str, ...] = (
    "server error",
    "server_error",
    "internal server error",
    "bad gateway",
    "gateway timeout",
)
_RATE_LIMIT_STATUS_RE = re.compile(r"\b429\b")
_OVERLOADED_STATUS_RE = re.compile(r"\b(?:503|529)\b")
_SERVER_STATUS_RE = re.compile(r"\b(?:500|502|504|520|522|524)\b")
_TIMEOUT_TEXT_MARKERS: tuple[str, ...] = ("timeout", "timed out")
_CONNECTION_TEXT_MARKERS: tuple[str, ...] = ("connection",)
_CONTENT_FILTER_KINDS: frozenset[str] = frozenset({"content_filter", "refusal"})
_CLIENT_ERROR_STATUS_CODES: frozenset[int] = frozenset({400, 404, 422})

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 409, 429})
_SERVER_STATUS_CODES: frozenset[int] = frozenset({500, 502, 504, 520, 522, 524})
_OVERLOADED_STATUS_CODES: frozenset[int] = frozenset({503, 529})

_FALLBACK_TOKEN_MARKERS: tuple[str, ...] = (
    "rate_limit",
    "rate limit",
    "too_many_requests",
    "too many requests",
    "overloaded",
    "server_error",
    "server error",
    "temporarily unavailable",
    "timeout",
    "timed out",
    "connection",
    "empty",
    "insufficient_quota",
    "insufficient quota",
    "quota_exceeded",
    "quota exceeded",
    "quota_exhausted",
    "quota exhausted",
    "billing_hard_limit",
    "insufficient_balance",
    "balance",
    "out of credits",
)


@dataclass(frozen=True, slots=True)
class ProviderErrorClassification:
    """Orthogonal policy flags derived from one normalized provider error."""

    category: ErrorCategory
    retryable: bool
    fallbackable: bool
    legacy_quota_fallbackable: bool
    rotatable: bool
    context_overflow: bool
    payload_too_large: bool
    retry_after_s: float | None = None


def _norm(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()


def _is_overflow_excluded(text: str) -> bool:
    return any(pattern.search(text) for pattern in _OVERFLOW_EXCLUSION_PATTERNS)


def _matches_context_overflow(
    status: int | None,
    error_type: str,
    error_code: str,
    text: str,
) -> bool:
    if _is_overflow_excluded(text):
        return False
    if error_code in _OVERFLOW_CODES or error_type in _OVERFLOW_CODES:
        return True
    if status == 413 and ("request_too_large" in (error_code, error_type) or "request_too_large" in text):
        return True
    return any(pattern.search(text) for pattern in _OVERFLOW_PATTERNS)


def _is_explicit_structured_auth(
    kind: str,
    error_type: str,
    error_code: str,
) -> bool:
    if kind in _AUTHENTICATION_ERROR_KINDS:
        return True
    values = (kind, error_type, error_code)
    return any(token in value for value in values for token in _AUTHENTICATION_ERROR_TOKENS)


def _is_auth(
    status: int | None,
    kind: str,
    error_type: str,
    error_code: str,
    text: str,
) -> bool:
    if _is_explicit_structured_auth(kind, error_type, error_code):
        return True
    if status in {401, 403}:
        return True
    return any(token in text for token in _AUTHENTICATION_ERROR_TOKENS)


def _is_arrearage(
    status: int | None,
    error_type: str,
    error_code: str,
    text: str,
) -> bool:
    if status == 402:
        return True
    if any(token in _NON_RETRYABLE_QUOTA_TOKENS for token in (error_type, error_code) if token):
        return True
    # Exclude "billing limit" from general arrearage only if it's purely generic
    # "billing" — note "billing limit" IS in _NON_RETRYABLE_QUOTA_TEXT_MARKERS,
    # whereas "billing address" is not.
    return any(
        marker in text
        for marker in _NON_RETRYABLE_QUOTA_TEXT_MARKERS
        if marker != "billing limit"
    )


def _is_legacy_quota_exhaustion(
    error_type: str,
    error_code: str,
    text: str,
) -> bool:
    tokens = {t for t in (error_type, error_code) if t}
    if tokens:
        return any(t in _NON_RETRYABLE_QUOTA_TOKENS for t in tokens)
    has_quota = any(marker in text for marker in _NON_RETRYABLE_QUOTA_TEXT_MARKERS)
    if not has_quota:
        return False
    if "all configured api keys" in text or "all api keys exhausted" in text:
        return True
    if any(
        marker in text
        for marker in _RATE_LIMIT_TEXT_MARKERS
        if marker != "访问量过大"
    ):
        return False
    return True


def _is_legacy_rate_limit(
    status: int | None,
    error_type: str,
    error_code: str,
    text: str,
) -> bool:
    if status == 429 and not _is_legacy_quota_exhaustion(error_type, error_code, text):
        return True
    has_rate_limit = any(
        marker in text
        for marker in _RATE_LIMIT_TEXT_MARKERS
        if marker not in {"速率限制", "访问量过大"}
    )
    has_quota = any(marker in text for marker in _NON_RETRYABLE_QUOTA_TEXT_MARKERS)
    return has_rate_limit and not has_quota


def _is_429_retryable(
    error_type: str,
    error_code: str,
    text: str,
) -> bool:
    tokens = {t for t in (error_type, error_code) if t}
    if any(token in _NON_RETRYABLE_QUOTA_TOKENS for token in tokens):
        return False
    if any(
        marker in text
        for marker in _NON_RETRYABLE_QUOTA_TEXT_MARKERS
        if marker != "billing limit"
    ):
        return False
    if any(token in _RETRYABLE_429_TOKENS or token in _OVERLOADED_TOKENS for token in tokens):
        return True
    if any(
        marker in text
        for marker in _RATE_LIMIT_TEXT_MARKERS
        if marker != "访问量过大"
    ):
        return True
    return True


def classify_error_fields(
    *,
    status_code: int | None = None,
    error_kind: str | None = None,
    error_type: str | None = None,
    error_code: str | None = None,
    content: str | None = None,
    error_should_retry: bool | None = None,
    retry_after_s: float | None = None,
) -> ProviderErrorClassification:
    """Classify one provider error from its normalized response fields."""
    status = int(status_code) if status_code is not None else None
    kind = _norm(error_kind)
    etype = _norm(error_type)
    ecode = _norm(error_code)
    text = (content or "").lower()

    payload_too_large = status == 413 or any(
        marker in value
        for value in (kind, etype, ecode, text)
        for marker in _PAYLOAD_TOO_LARGE_MARKERS
    )
    context_overflow = _matches_context_overflow(status, etype, ecode, text)
    arrearage = _is_arrearage(status, etype, ecode, text)
    content_filter = (
        kind in _CONTENT_FILTER_KINDS
        or etype in _CONTENT_FILTER_KINDS
        or ecode in _CONTENT_FILTER_KINDS
    )
    explicit_structured_auth = _is_explicit_structured_auth(kind, etype, ecode)
    non_fallback_kind = (
        context_overflow
        or content_filter
        or kind in {"context_length", "invalid_request"}
        or etype in {"context_length", "invalid_request"}
        or ecode in {"context_length", "invalid_request"}
    )
    auth = explicit_structured_auth or (
        not non_fallback_kind and _is_auth(status, kind, etype, ecode, text)
    )

    legacy_quota_fallbackable = _is_legacy_quota_exhaustion(
        etype, ecode, text,
    ) or _is_legacy_rate_limit(status, etype, ecode, text)

    explicit_client_error = status in _CLIENT_ERROR_STATUS_CODES or kind == "invalid_request"

    # Determine canonical category
    if context_overflow:
        category: ErrorCategory = "context_overflow"
    elif payload_too_large:
        category = "payload_too_large"
    elif auth:
        category = "auth"
    elif arrearage:
        category = "quota_billing"
    elif content_filter:
        category = "content_filter"
    elif explicit_client_error:
        category = "invalid_request"
    elif (
        status in _OVERLOADED_STATUS_CODES
        or kind == "overloaded"
        or etype in _OVERLOADED_TOKENS
        or ecode in _OVERLOADED_TOKENS
    ):
        category = "overloaded"
    elif (
        status == 429
        or etype in _RETRYABLE_429_TOKENS
        or ecode in _RETRYABLE_429_TOKENS
        or _RATE_LIMIT_STATUS_RE.search(text) is not None
        or any(
            marker in text
            for marker in ("rate limit", "rate_limit", "too many requests", "速率限制", "访问量过大")
        )
    ):
        category = "rate_limit"
    elif (
        _OVERLOADED_STATUS_RE.search(text) is not None
        or any(marker in text for marker in _OVERLOADED_TEXT_MARKERS)
    ):
        category = "overloaded"
    elif kind == "timeout" or status == 408 or any(marker in text for marker in _TIMEOUT_TEXT_MARKERS):
        category = "timeout"
    elif kind == "connection" or any(marker in text for marker in _CONNECTION_TEXT_MARKERS):
        category = "connection"
    elif (
        (status is not None and (status in _SERVER_STATUS_CODES or status >= 500))
        or kind == "server_error"
        or _SERVER_STATUS_RE.search(text) is not None
        or any(marker in text for marker in _SERVER_ERROR_TEXT_MARKERS)
    ):
        category = "server_error"
    elif kind == "empty_response" or "empty" in text:
        category = "empty_response"
    else:
        category = "unknown"

    # Compute retryable (mirrors LLMProvider.is_transient_response semantics)
    if error_should_retry is not None:
        retryable = bool(error_should_retry)
    elif context_overflow or payload_too_large or auth or arrearage or content_filter or explicit_client_error:
        retryable = False
    elif status == 429:
        retryable = _is_429_retryable(etype, ecode, text)
    elif status is not None and (status in _RETRYABLE_STATUS_CODES or status >= 500):
        retryable = True
    elif kind in {"timeout", "connection", "rate_limit", "overloaded", "server_error"}:
        retryable = True
    elif category in {"rate_limit", "overloaded", "server_error", "timeout", "connection"}:
        retryable = True
    else:
        retryable = any(marker in text for marker in _RATE_LIMIT_TEXT_MARKERS)

    # Compute fallbackable (mirrors FallbackProvider._should_fallback semantics)
    if auth or arrearage:
        fallbackable = True
    elif context_overflow or content_filter or kind == "invalid_request":
        fallbackable = False
    elif error_should_retry is False:
        fallbackable = False
    elif status in _CLIENT_ERROR_STATUS_CODES:
        fallbackable = False
    elif error_should_retry is True:
        fallbackable = True
    elif status is not None and (status in {408, 409, 429} or 500 <= status <= 599):
        fallbackable = True
    elif category in {"rate_limit", "overloaded", "server_error", "timeout", "connection", "empty_response"}:
        fallbackable = True
    else:
        fallbackable = any(
            token in value
            for value in (kind, etype, ecode, text)
            for token in _FALLBACK_TOKEN_MARKERS
        )

    # Compute rotatable (mirrors PooledProvider._rotation_cooldown semantics)
    rotatable = (
        _compute_rotation_cooldown(
            status,
            kind,
            text,
            etype=etype,
            ecode=ecode,
            arrearage=arrearage,
            auth=auth,
            context_overflow=context_overflow,
            content_filter=content_filter,
        )
        is not None
    )

    return ProviderErrorClassification(
        category=category,
        retryable=retryable,
        fallbackable=fallbackable,
        legacy_quota_fallbackable=legacy_quota_fallbackable,
        rotatable=rotatable,
        context_overflow=context_overflow,
        payload_too_large=payload_too_large,
        retry_after_s=retry_after_s,
    )


def _compute_rotation_cooldown(
    status: int | None,
    kind: str,
    text: str,
    *,
    etype: str = "",
    ecode: str = "",
    arrearage: bool = False,
    auth: bool = False,
    context_overflow: bool = False,
    content_filter: bool = False,
) -> float | None:
    if auth or context_overflow or content_filter or status in {400, 401, 403, 404, 422}:
        return None
    if status not in (402, 429, 503, 529) and (
        "timeout" in text or "timed out" in text or kind == "timeout"
    ):
        return None
    overloaded = (
        status in _OVERLOADED_STATUS_CODES
        or kind == "overloaded"
        or etype in _OVERLOADED_TOKENS
        or ecode in _OVERLOADED_TOKENS
        or _OVERLOADED_STATUS_RE.search(text) is not None
        or any(marker in text for marker in ("high demand", "unavailable", "overloaded"))
    )
    eligible = (
        arrearage
        or overloaded
        or status in (402, 429)
        or _RATE_LIMIT_STATUS_RE.search(text) is not None
        or any(
            marker in text
            for marker in (
                "rate limit",
                "rate_limit",
                "quota",
                "resource_exhausted",
            )
        )
    )
    if not eligible:
        return None
    if overloaded or any(marker in text for marker in ("timeout", "timed out")):
        return 15.0
    quota = arrearage or any(marker in text for marker in _NON_RETRYABLE_QUOTA_TEXT_MARKERS)
    definitive = "all configured api keys" in text or "all api keys exhausted" in text
    transient = any(
        marker in text
        for marker in _RATE_LIMIT_TEXT_MARKERS
        if marker not in {"速率限制", "访问量过大"}
    )
    if (quota and (definitive or not transient)) or any(
        marker in text for marker in ("current quota", "plan and billing", "resource_exhausted")
    ):
        return 1800.0
    return 60.0


def rotation_cooldown_s(response: LLMResponse) -> float | None:
    """Return the credential rotation cooldown in seconds, or None if not rotatable."""
    if response.finish_reason != "error":
        return None
    status = int(response.error_status_code) if response.error_status_code is not None else None
    kind = _norm(response.error_kind)
    etype = _norm(response.error_type)
    ecode = _norm(response.error_code)
    text = (response.content or "").lower()
    context_overflow = _matches_context_overflow(status, etype, ecode, text)
    content_filter = (
        kind in _CONTENT_FILTER_KINDS
        or etype in _CONTENT_FILTER_KINDS
        or ecode in _CONTENT_FILTER_KINDS
    )
    auth = _is_explicit_structured_auth(kind, etype, ecode) or (
        not context_overflow and not content_filter and _is_auth(status, kind, etype, ecode, text)
    )
    return _compute_rotation_cooldown(
        status,
        kind,
        text,
        etype=etype,
        ecode=ecode,
        arrearage=_is_arrearage(status, etype, ecode, text),
        auth=auth,
        context_overflow=context_overflow,
        content_filter=content_filter,
    )


def classify_provider_error(response: LLMResponse) -> ProviderErrorClassification:
    """Classify one ``LLMResponse`` with all orthogonal provider policy flags."""
    retry_after = (
        response.error_retry_after_s
        if response.error_retry_after_s is not None and response.error_retry_after_s > 0
        else (
            response.retry_after
            if response.retry_after is not None and response.retry_after > 0
            else None
        )
    )
    return classify_error_fields(
        status_code=response.error_status_code,
        error_kind=response.error_kind,
        error_type=response.error_type,
        error_code=response.error_code,
        content=response.content,
        error_should_retry=response.error_should_retry,
        retry_after_s=retry_after,
    )
