"""OpenAI-compatible provider for all non-Anthropic LLM APIs."""

# pyright: reportPrivateImportUsage=false

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import secrets
import string
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import replace
from ipaddress import ip_address
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlparse, urlsplit

from loguru import logger
from pydantic.alias_generators import to_snake

from kohaku.providers.base import (
    GenerationSettings,
    LLMProvider,
    LLMResponse,
    LLMUsage,
    PreparedRequestBudgetPreview,
    PreparedRequestRoute,
    ProviderCallContext,
    ProviderConversationState,
    ProviderConversationTransportReceipt,
    ToolCallRequest,
    is_auxiliary_request,
    parse_tool_arguments,
    record_transport_attempt,
    resolve_stream_idle_timeout_s,
    tool_arguments_json_for_replay,
    track_stream_delivery,
)
from kohaku.providers.capabilities import ModelCapabilities, model_capabilities_from_metadata
from kohaku.providers.image_history import (
    MAX_TOOL_IMAGE_BATCH_BYTES,
    MAX_TOOL_IMAGES_PER_BATCH,
    recent_image_messages,
)
from kohaku.providers.native_compaction import NativeCompaction, extract_native_compaction
from kohaku.providers.openai_responses import (
    MISSING_TERMINAL_EVENT_MESSAGE,
    ReplayTarget,
    ResponsesStreamCapture,
    build_responses_state,
    capture_reasoning_replay,
    consume_sdk_stream,
    convert_tools,
    input_has_replayed_reasoning,
    is_compaction_compatibility_error,
    is_replayable_finish_reason,
    parse_response_output,
    prepare_responses_input,
    replay_target_for,
    resolve_compact_threshold,
    responses_state_matches,
    supports_all_turns_reasoning_context,
)
from kohaku.providers.openai_responses.reasoning_replay import REASONING_REPLAY_KEY
from kohaku.providers.openai_responses.replay_route import (
    ALL_TURNS_REASONING_CONTEXT,
    ENCRYPTED_REASONING_INCLUDE,
    FALLBACK_REASONING_CONTEXT,
    apply_replay_fallback,
)
from kohaku.providers.output_budget import CHAT_COMPLETIONS_AUTO_OUTPUT_CAP
from kohaku.providers.provider_policy import (
    DEFAULT_ESTIMATED_COMPAT_MAX_REQUEST_BYTES,
    ProviderPolicy,
    RequestAccountingPolicy,
)
from kohaku.providers.request_budget import (
    BackendContextOverflow,
    FinalizedRequestBudgetExceeded,
    GovernedRequestConflictError,
    LocalRequestUsageReceipt,
    LocalUsageAnchor,
    ProviderRequestLimits,
    ProviderRequestRejected,
    RequestBudgetPolicy,
    RequestPayloadBytesExceeded,
    TransportIdentity,
    TransportMeasurement,
    is_soft_admissible_measurement,
    measure_finalized_request,
)
from kohaku.utils.helpers import anchored_response_input_tokens

if TYPE_CHECKING:
    from openai import AsyncOpenAI as AsyncOpenAIType

    from kohaku.providers.registry import ProviderModelSpec, ProviderSpec

# Module-level placeholder — set lazily by _ensure_client on first real
# use, or replaced by tests via ``patch(...)``.  Kept as a plain name so
# that ``unittest.mock.patch`` can find and replace it.
AsyncOpenAI: Any = None

_GEMINI_SKIP_THOUGHT_SIGNATURE = "skip_thought_signature_validator"


def _is_hosted_web_search_type(value: object) -> bool:
    return isinstance(value, str) and (
        value == "web_search" or value.startswith("web_search_")
    )


def _is_hosted_web_search_tool(tool: object) -> bool:
    if not isinstance(tool, dict):
        return False
    tool_type = cast(dict[object, object], tool).get("type")
    return _is_hosted_web_search_type(tool_type)


def _is_named_function_tool(tool: object, name: str) -> bool:
    """Return whether a Responses tool is a function with the given name."""
    if not isinstance(tool, dict):
        return False
    record = cast(dict[object, object], tool)
    if record.get("type") != "function":
        return False
    function = record.get("function")
    if isinstance(function, dict):
        return cast(dict[object, object], function).get("name") == name
    return record.get("name") == name

_ALLOWED_MSG_KEYS = frozenset({
    "role", "content", "tool_calls", "tool_call_id", "name",
    "reasoning_content", "extra_content",
})
# The Responses conversion additionally keeps the in-memory reasoning replay
# payload. It is never in _ALLOWED_MSG_KEYS, so no Chat Completions wire can
# carry it.
_RESPONSES_ALLOWED_MSG_KEYS = _ALLOWED_MSG_KEYS | {REASONING_REPLAY_KEY}
_ALNUM = string.ascii_letters + string.digits

_STANDARD_TC_KEYS = frozenset({"id", "type", "index", "function"})
_STANDARD_FN_KEYS = frozenset({"name", "arguments"})
_DEFAULT_OPENROUTER_HEADERS = {
    "HTTP-Referer": "https://github.com/HKUDS/nanobot",
    "X-OpenRouter-Title": "nanobot",
    "X-OpenRouter-Categories": "cli-agent,personal-agent",
}
_KIMI_K3_MODEL = "kimi-k3"
_KIMI_THINKING_MODELS: frozenset[str] = frozenset({
    "kimi-k2.5",
    "kimi-k2.6",
    "kimi-k2.7",
    "kimi-k2.7-code",
    "kimi-k2.7-code-highspeed",
    "k2.6-code-preview",
})
_KIMI_ALWAYS_THINKING_MODELS: frozenset[str] = frozenset({
    "kimi-k2.7-code",
    "kimi-k2.7-code-highspeed",
})
_KIMI_SERVER_MANAGED_TEMPERATURE_MODELS: frozenset[str] = frozenset({
    "kimi-k2.5",
    "kimi-k2.6",
})
_DEEPSEEK_MULTIMODAL_MODELS: frozenset[str] = frozenset({
    "deepseek-v4-flash-vision-exp",
})
_TEXT_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_TEXT_TOOL_CALL_PREFIX = "<tool_call>"
# Thinking-capable MiMo models per Xiaomi docs (see
# tests/providers/test_xiaomi_mimo_thinking.py). mimo-v2-flash is omitted
# because it does not support thinking.
_MIMO_THINKING_MODELS: frozenset[str] = frozenset({
    "mimo-v2.5-pro",
    "mimo-v2.5",
    "mimo-v2-pro",
    "mimo-v2-omni",
})
_OPENAI_COMPAT_REQUEST_TIMEOUT_S = 120.0

# Maps ProviderSpec.thinking_style → extra_body builder.
# Each builder takes a bool (thinking_enabled) and returns the dict to
# merge into extra_body, keeping the style→wire-format mapping in one place.
_THINKING_STYLE_MAP: dict[
    str,
    Callable[[bool], dict[str, Any]],
] = {
    "thinking_type": lambda on: {"thinking": {"type": "enabled" if on else "disabled"}},
    "enable_thinking": lambda on: {"enable_thinking": on},
    "reasoning_split": lambda on: {"reasoning_split": on},
}
_GATEWAY_REASONING_STYLE_MAP: dict[
    str,
    Callable[[str], dict[str, Any]],
] = {
    "reasoning_effort": lambda effort: {"reasoning": {"effort": effort}},
}
_QWEN_THINKING_MODELS: frozenset[str] = frozenset({
    "qwen3.7-max",
    "qwen3.7-plus",
    "qwen3.6-max-preview",
    "qwen3.6-plus",
    "qwen3.6-flash",
    "qwen3.5-plus",
    "qwen3.5-flash",
})

_MODEL_THINKING_STYLES: dict[str, str] = {
    **dict.fromkeys(_KIMI_THINKING_MODELS, "thinking_type"),
    **dict.fromkeys(_MIMO_THINKING_MODELS, "thinking_type"),
    **dict.fromkeys(_QWEN_THINKING_MODELS, "enable_thinking"),
}


def _model_slug(model_name: str) -> str:
    return model_name.lower().rsplit("/", 1)[-1]


def _provider_prefix_key(name: str) -> str:
    return to_snake(name.replace("-", "_")).lower()


_OPENAI_REASONING_GPT_RE = re.compile(r"gpt-(?:[5-9]|\d{2,})(?:$|[.-])")


def _is_openai_reasoning_model(model_name: str) -> bool:
    """Return True for OpenAI reasoning model slugs (GPT-5 onward and o-series)."""
    slug = _model_slug(model_name)
    return _OPENAI_REASONING_GPT_RE.search(slug) is not None or any(
        slug == p or slug.startswith((p + "-", p + ".")) for p in ("o1", "o3", "o4")
    )


def _requires_max_completion_tokens(model_name: str) -> bool:
    """Return True for models that require ``max_completion_tokens``."""
    return _model_slug(model_name) == _KIMI_K3_MODEL or _is_openai_reasoning_model(model_name)


def _model_thinking_style(model_name: str) -> str:
    return _MODEL_THINKING_STYLES.get(_model_slug(model_name), "")


def _thinking_styles_for(spec: ProviderSpec | None, model_name: str) -> list[str]:
    styles: list[str] = []
    if spec and spec.thinking_style:
        styles.append(spec.thinking_style)
    model_style = _model_thinking_style(model_name)
    if model_style and model_style not in styles:
        styles.append(model_style)
    return styles


def _thinking_extra_body(style: str, thinking_enabled: bool) -> dict[str, Any] | None:
    builder = _THINKING_STYLE_MAP.get(style)
    return builder(thinking_enabled) if builder else None


def _gateway_reasoning_extra_body(style: str, effort: str | None) -> dict[str, Any] | None:
    if not effort:
        return None
    builder = _GATEWAY_REASONING_STYLE_MAP.get(style)
    return builder(effort) if builder else None


def _openai_compat_timeout_s() -> float:
    """Return the bounded request timeout used for OpenAI-compatible providers."""
    return _float_env("KOHAKU_OPENAI_COMPAT_TIMEOUT_S", _OPENAI_COMPAT_REQUEST_TIMEOUT_S)


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        logger.warning("Ignoring invalid {}={!r}; using {}", name, raw, default)
        return default
    if value <= 0:
        logger.warning("Ignoring non-positive {}={!r}; using {}", name, raw, default)
        return default
    return value


def _short_tool_id() -> str:
    """9-char alphanumeric ID compatible with all providers (incl. Mistral)."""
    return "".join(secrets.choice(_ALNUM) for _ in range(9))


def _strip_json_fence(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```") or not stripped.endswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) < 2:
        return stripped
    return "\n".join(lines[1:-1]).strip()


def _extract_text_tool_calls(content: str | None) -> tuple[str | None, list[ToolCallRequest]]:
    """Normalize common text-format tool call blocks into structured calls."""
    if not content or "<tool_call>" not in content:
        return content, []

    tool_calls: list[ToolCallRequest] = []
    spans: list[tuple[int, int]] = []
    for match in _TEXT_TOOL_CALL_RE.finditer(content):
        try:
            raw_payload: object = json.loads(
                _strip_json_fence(match.group(1))
            )
        except Exception:
            continue
        if not isinstance(raw_payload, dict):
            continue
        payload = cast(dict[str, Any], raw_payload)

        nested = cast(object, payload.get("tool_call"))
        if isinstance(nested, dict):
            payload = cast(dict[str, Any], nested)
        function = cast(object, payload.get("function"))
        if not isinstance(function, dict):
            function = payload
        function_data = cast(dict[str, Any], function)
        name = cast(object, function_data.get("name"))
        if not isinstance(name, str) or not name:
            continue

        arguments = function_data.get(
            "arguments",
            payload.get("arguments", {}),
        )
        tool_calls.append(ToolCallRequest(
            id=str(payload.get("id") or _short_tool_id()),
            name=name,
            arguments=parse_tool_arguments(arguments),
        ))
        spans.append(match.span())

    if not tool_calls:
        return content, []

    visible_parts: list[str] = []
    last = 0
    for start, end in spans:
        visible_parts.append(content[last:start])
        last = end
    visible_parts.append(content[last:])
    visible_content = "".join(visible_parts).strip() or None
    return visible_content, tool_calls


def _reject_unparsed_tool_output(response: LLMResponse) -> LLMResponse:
    """Reject a bare tool envelope without guessing executable XML arguments.

    Run after native/JSON tool parsing. Fenced or inline examples are ordinary
    text; only a response starting with the protocol envelope is a candidate.
    The runner owns the bounded corrective retry, not provider network retries.
    """
    if (
        not response.has_tool_calls
        and response.finish_reason in {"stop", "tool_calls", "function_call"}
        and (response.content or "").lstrip().startswith(_TEXT_TOOL_CALL_PREFIX)
    ):
        response.content = (
            "The model returned an invalid tool request instead of an answer. Please try again."
        )
        response.finish_reason = "error"
        response.error_kind = "malformed_tool_output"
        response.error_should_retry = False
    return response


def _get(obj: object, key: str) -> Any:
    """Get a value from dict or object attribute, returning None if absent."""
    if isinstance(obj, dict):
        return cast(dict[str, Any], obj).get(key)
    return getattr(obj, key, None)


def _coerce_dict(value: object) -> dict[str, Any] | None:
    """Try to coerce *value* to a dict; return None if not possible or empty."""
    if value is None:
        return None
    if isinstance(value, dict):
        return cast(dict[str, Any], value) if value else None
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped: object = model_dump()
        if isinstance(dumped, dict) and dumped:
            return cast(dict[str, Any], dumped)
    return None


def _extract_tc_extras(tc: Any) -> tuple[
    dict[str, Any] | None,
    dict[str, Any] | None,
    dict[str, Any] | None,
]:
    """Extract (extra_content, provider_specific_fields, fn_provider_specific_fields).

    Works for both SDK objects and dicts.  Captures Gemini ``extra_content``
    verbatim and any non-standard keys on the tool-call / function.
    """
    extra_content = _coerce_dict(_get(tc, "extra_content"))

    tc_dict = _coerce_dict(tc)
    prov = None
    fn_prov = None
    if tc_dict is not None:
        leftover = {k: v for k, v in tc_dict.items()
                    if k not in _STANDARD_TC_KEYS and k != "extra_content" and v is not None}
        if leftover:
            prov = leftover
        fn = _coerce_dict(tc_dict.get("function"))
        if fn is not None:
            fn_leftover = {k: v for k, v in fn.items()
                          if k not in _STANDARD_FN_KEYS and v is not None}
            if fn_leftover:
                fn_prov = fn_leftover
    else:
        prov = _coerce_dict(_get(tc, "provider_specific_fields"))
        fn_obj = _get(tc, "function")
        if fn_obj is not None:
            fn_prov = _coerce_dict(_get(fn_obj, "provider_specific_fields"))

    return extra_content, prov, fn_prov


def _uses_openrouter_attribution(spec: "ProviderSpec | None", api_base: str | None) -> bool:
    """Apply Kohaku attribution headers to OpenRouter requests by default."""
    if spec and spec.name == "openrouter":
        return True
    return bool(api_base and "openrouter" in api_base.lower())


_RESPONSES_FAILURE_THRESHOLD = 3
_RESPONSES_PROBE_INTERVAL_S = 300  # 5 minutes


def _is_local_endpoint(
    spec: "ProviderSpec | None",
    api_base: str | None,
) -> bool:
    """Return True when the endpoint is a local or LAN model server.

    Matches either the provider spec's ``is_local`` flag or common private-
    network patterns in the base URL (localhost, 127.x, 192.168.x, 10.x,
    172.16-31.x, Docker ``host.docker.internal``).
    """
    if spec and spec.is_local:
        return True
    if not api_base:
        return False
    raw = api_base.strip().lower()
    parsed = urlparse(raw if "://" in raw else f"//{raw}")
    try:
        host = parsed.hostname
    except ValueError:
        return False
    if host in {"localhost", "host.docker.internal"}:
        return True
    if not host:
        return False
    try:
        addr = ip_address(host)
    except ValueError:
        return False
    return addr.is_loopback or addr.is_private


def _is_direct_openai_base(api_base: str | None) -> bool:
    """Return True for direct OpenAI endpoints, not generic OpenAI-compatible gateways."""
    if not api_base:
        return True
    normalized = api_base.strip().lower().rstrip("/")
    return "api.openai.com" in normalized and "openrouter" not in normalized


def _normalized_direct_openai_responses_endpoint(api_base: str | None) -> str | None:
    """Return the sole direct OpenAI Responses base eligible for binding."""
    if api_base is None:
        return "https://api.openai.com/v1"
    try:
        parsed = urlsplit(api_base.strip())
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme.lower() != "https"
        or parsed.hostname is None
        or parsed.hostname.lower() != "api.openai.com"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or port is not None
        or parsed.path.rstrip("/") not in {"", "/v1"}
    ):
        return None
    return "https://api.openai.com/v1"


def _responses_circuit_key(
    model: str | None,
    default_model: str,
    reasoning_effort: str | None,
) -> str:
    model_name = (model or default_model).lower()
    effort = reasoning_effort.lower() if isinstance(reasoning_effort, str) else ""
    return f"{model_name}:{effort}"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *override* into *base*, returning a new dict.

    Nested dicts are merged key-by-key; all other types in *override*
    replace the corresponding key in *base*.
    """
    merged = dict(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(
                cast(dict[str, Any], merged[key]),
                cast(dict[str, Any], value),
            )
        else:
            merged[key] = value
    return merged


def _merge_unique_list(base: object, override: object) -> object:
    """Append list values while preserving order and removing duplicates."""
    if not isinstance(base, list) or not isinstance(override, list):
        return override
    result: list[object] = []
    seen: set[str] = set()
    for value in [
        *cast(list[object], base),
        *cast(list[object], override),
    ]:
        try:
            key = json.dumps(value, sort_keys=True, ensure_ascii=False)
        except Exception:
            key = repr(value)
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result


def _merge_chat_extra_body(
    kwargs: dict[str, Any],
    extra_body: dict[str, Any],
) -> dict[str, Any]:
    """Merge configured Chat Completions fields without clobbering tools."""
    regular_extra = {key: value for key, value in extra_body.items() if key != "tools"}
    merged = dict(kwargs)
    if regular_extra:
        existing = kwargs.get("extra_body", {})
        merged["extra_body"] = _deep_merge(existing, regular_extra)

    if "tools" in extra_body:
        current_tools = kwargs.get("tools")
        configured_tools = extra_body["tools"]
        if isinstance(current_tools, list) and isinstance(configured_tools, list):
            merged["tools"] = [*current_tools, *configured_tools]
        else:
            merged["tools"] = configured_tools

    return merged


def _merge_responses_extra_body(
    body: dict[str, Any],
    extra_body: dict[str, Any],
) -> dict[str, Any]:
    """Merge configured Responses API body fields without clobbering tools."""
    reserved = {"include", "tools"}
    regular_extra = {key: value for key, value in extra_body.items() if key not in reserved}
    merged = _deep_merge(body, regular_extra)

    if "include" in extra_body:
        merged["include"] = _merge_unique_list(body.get("include"), extra_body["include"])

    if "tools" in extra_body:
        current_tools = body.get("tools")
        configured_tools = extra_body["tools"]
        if isinstance(current_tools, list) and isinstance(configured_tools, list):
            merged["tools"] = [*current_tools, *configured_tools]
        else:
            merged["tools"] = configured_tools

    return merged


class OpenAICompatProvider(LLMProvider):
    """Unified provider for all OpenAI-compatible APIs.

    Receives a resolved ``ProviderSpec`` from the caller — no internal
    registry lookups needed.
    """

    _native_compaction_available = True
    # Sticky per-instance switches, cleared when the route rejects the feature.
    _reasoning_replay_available = True
    _reasoning_context_available = True
    # A tool batch that returns images (for example a video tool's sampled
    # review frames) is bounded by count and bytes so one call cannot flood the
    # local vision context. The token budget still allows far more than this at
    # ordinary frame sizes, so the previous value of 3 left a review of a 5 s
    # clip mostly unseen. Six covers a short clip's sampled frames; the byte
    # limit below remains the hard ceiling.
    supports_prompt_cache_key = False
    _MAX_LOCAL_TOOL_IMAGES_PER_BATCH = MAX_TOOL_IMAGES_PER_BATCH
    _MAX_LOCAL_TOOL_IMAGE_BATCH_BYTES = MAX_TOOL_IMAGE_BATCH_BYTES

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        default_model: str = "gpt-4o",
        extra_headers: dict[str, str] | None = None,
        spec: ProviderSpec | None = None,
        extra_body: dict[str, Any] | None = None,
        api_type: str = "auto",
        extra_query: dict[str, str] | None = None,
        proxy: str | None = None,
        provider_name: str = "openai",
        timeout: float | None = None,
        policy: ProviderPolicy | None = None,
        supports_native_tool_search: bool = False,
    ):
        super().__init__(api_key, api_base, provider_name=provider_name)
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("Provider timeout must be finite and positive")
        self._configured_timeout = max(5.0, timeout) if timeout is not None else None
        self.default_model = default_model
        self.extra_headers = dict(extra_headers) if extra_headers is not None else {}
        self._spec = spec
        self._extra_body: dict[str, Any] = dict(extra_body or {})
        self.policy = (
            policy
            if policy is not None
            else spec.policy if spec is not None else ProviderPolicy()
        )
        self._request_budget_policy: RequestBudgetPolicy = (
            RequestAccountingPolicy.ESTIMATED_COMPAT.value
            if self.policy.request_accounting
            is RequestAccountingPolicy.ESTIMATED_COMPAT
            else "strict"
        )
        self._api_type = api_type if spec and spec.name == "openai" else "auto"
        self._extra_query = dict(extra_query) if extra_query is not None else {}
        self._proxy = proxy or None
        self._native_compaction_available = True

        effective_base = api_base or (spec.default_api_base if spec else None) or None
        self._effective_base = effective_base
        self._default_headers = {"x-session-affinity": uuid.uuid4().hex}
        if _uses_openrouter_attribution(spec, effective_base):
            self._default_headers.update(_DEFAULT_OPENROUTER_HEADERS)
        if self.extra_headers:
            self._default_headers.update(self.extra_headers)
        self._api_key_for_client = api_key or "no-key"
        self._bound_state_credential = api_key if isinstance(api_key, str) and api_key.strip() else None
        self._bound_state_endpoint = _normalized_direct_openai_responses_endpoint(
            effective_base
        )
        self.supports_native_tool_search = (
            supports_native_tool_search and self._bound_state_endpoint is not None
            and self._api_type == "responses"
        )
        self.supports_prompt_cache_key = (
            self._bound_state_endpoint is not None
            and (spec.name if spec is not None else provider_name) == "openai"
        )
        self._bound_state_wire_headers = dict(self._default_headers)
        self._bound_state_wire_query = dict(self._extra_query)
        self._bound_state_construction_eligible = (
            spec is not None
            and spec.name == "openai"
            and api_type == "responses"
            and self._bound_state_credential is not None
            and self._bound_state_endpoint is not None
            and extra_headers is None
            and extra_query is None
            and not self._extra_body
        )
        self._is_local = _is_local_endpoint(spec, effective_base)

        # Lazy-init: the OpenAI client and its httpx transport are expensive
        # to create (~700 ms on Windows). Defer until first use.
        self._client: AsyncOpenAIType | None = None
        self._client_lock = asyncio.Lock()

        # Responses API circuit breaker: skip after repeated failures,
        # probe again after _RESPONSES_PROBE_INTERVAL_S seconds.
        self._responses_failures: dict[str, int] = {}
        self._responses_tripped_at: dict[str, float] = {}

    def _prepare_local_tool_image_batch(
        self,
        messages: list[dict[str, Any]],
        provider_context: ProviderCallContext | None,
    ) -> tuple[list[dict[str, Any]], ProviderCallContext | None]:
        """Bound the newest tool-image batch on the selected local leaf."""
        if not self._is_local or (
            provider_context is not None and provider_context.preserve_image_history
        ):
            return messages, provider_context
        byte_limit = self._MAX_LOCAL_TOOL_IMAGE_BATCH_BYTES
        if self.policy.max_request_bytes is not None:
            byte_limit = min(byte_limit, self.policy.max_request_bytes)
        prepared = recent_image_messages(
            messages,
            max_tool_images=self._MAX_LOCAL_TOOL_IMAGES_PER_BATCH,
            max_tool_image_bytes=byte_limit,
        )
        if prepared != messages and provider_context is not None:
            # A native prefix or usage anchor may still include the omitted images.
            provider_context = replace(
                provider_context,
                conversation_state=None,
                local_usage_anchor=None,
            )
        return prepared, provider_context

    def model_capabilities(
        self,
        model: str,
        *,
        context_window_tokens: int,
        max_output_tokens: int | None = None,
    ) -> ModelCapabilities:
        metadata_lookup = getattr(self._spec, "model_metadata", None)
        metadata = cast(
            "ProviderModelSpec | None",
            metadata_lookup(model) if callable(metadata_lookup) else None,
        )
        provider_name = getattr(
            self,
            "provider_name",
            getattr(self._spec, "name", "openai_compat"),
        )
        return model_capabilities_from_metadata(
            provider_name,
            model,
            metadata,
            context_window_tokens=context_window_tokens,
            max_output_tokens=max_output_tokens,
            image_pricing_mode=self._resolved_policy().image_pricing,
        )

    def _resolved_policy(self) -> ProviderPolicy:
        policy = getattr(self, "policy", None)
        if isinstance(policy, ProviderPolicy):
            return policy
        spec_policy = getattr(getattr(self, "_spec", None), "policy", None)
        return (
            spec_policy
            if isinstance(spec_policy, ProviderPolicy)
            else ProviderPolicy()
        )

    @property
    def supports_source_summary(self) -> bool:
        """Whether this route may use provider-preview source summaries."""
        policy = self._resolved_policy()
        return (
            policy.request_accounting
            is RequestAccountingPolicy.ESTIMATED_COMPAT
            and policy.supports_source_summary
        )

    @property
    def supports_prefix_summary(self) -> bool:
        """Enable Mode 1 historical-prefix reuse across all OpenAI-compatible routes."""
        return True

    @property
    def supports_usage_anchor(self) -> bool:
        """Whether this route may anchor estimates to reported prompt usage."""
        policy = self._resolved_policy()
        return (
            policy.request_accounting
            is RequestAccountingPolicy.ESTIMATED_COMPAT
            and policy.supports_usage_anchor
        )

    def _build_client(self) -> None:
        """Create the OpenAI client using the current module-level AsyncOpenAI."""
        import httpx

        timeout_s = self._configured_timeout if self._configured_timeout is not None else _openai_compat_timeout_s()
        http_client: httpx.AsyncClient | None = None
        if self._proxy:
            http_client = httpx.AsyncClient(
                timeout=timeout_s,
                proxy=self._proxy,
                trust_env=False,
                follow_redirects=True,
            )
        elif self._is_local:
            # Local model servers (Ollama, llama.cpp, vLLM) often close idle
            # HTTP connections before the client-side keepalive expires. When
            # two LLM calls happen seconds apart (e.g. heartbeat _decide then
            # process_direct), the second call may grab a now-dead pooled
            # connection, causing a transient APIConnectionError on every first
            # attempt. Disabling keepalive for local endpoints avoids this by
            # opening a fresh connection for each request, which is cheap on a
            # LAN. Cloud providers benefit from keepalive, so we leave the
            # default pool settings for them.
            #
            # Also disable proxy for local endpoints: when the host has
            # HTTP_PROXY / HTTPS_PROXY / ALL_PROXY set, httpx would try to
            # route local traffic through the proxy, which typically cannot
            # reach localhost or LAN addresses.
            _local_limits = httpx.Limits(keepalive_expiry=0)
            http_client = httpx.AsyncClient(
                limits=_local_limits,
                timeout=timeout_s,
                transport=httpx.AsyncHTTPTransport(proxy=None, limits=_local_limits),
            )
        # else: http_client stays None → SDK creates DefaultAsyncHttpxClient
        # which already reads proxy env vars via trust_env=True, has proper
        # connection limits, and follows redirects.
        self._client = AsyncOpenAI(
            api_key=self._api_key_for_client,
            base_url=self._effective_base,
            default_headers=self._default_headers,
            default_query=self._extra_query or None,
            max_retries=0,
            timeout=timeout_s,
            http_client=http_client,
        )

    async def _ensure_client(self) -> AsyncOpenAIType:
        """Return the shared OpenAI client, creating it on first call."""
        if self._client is not None:
            return self._client
        async with self._client_lock:
            if self._client is not None:
                return self._client
            global AsyncOpenAI
            if AsyncOpenAI is None:
                if os.environ.get("LANGFUSE_SECRET_KEY") and importlib.util.find_spec("langfuse"):
                    from langfuse.openai import AsyncOpenAI as _AsyncOpenAI
                else:
                    if os.environ.get("LANGFUSE_SECRET_KEY"):
                        logger.warning(
                            "LANGFUSE_SECRET_KEY is set but langfuse is not installed; "
                            "run `kohaku plugins enable langfuse` to enable tracing"
                        )
                    from openai import AsyncOpenAI as _AsyncOpenAI
                AsyncOpenAI = _AsyncOpenAI

            self._build_client()
            if self._client is None:
                raise RuntimeError("OpenAI client initialization did not produce a client")
            return self._client

    @classmethod
    def _apply_cache_control(
        cls,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        direct_tool_count: int | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        """Inject cache_control markers for prompt caching."""
        cache_marker = {"type": "ephemeral"}
        new_messages = list(messages)

        def _mark(msg: dict[str, Any]) -> dict[str, Any]:
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return {**msg, "content": [
                    {"type": "text", "text": content, "cache_control": cache_marker},
                ]}
            if isinstance(content, list) and content:
                nc = list(cast(list[dict[str, Any]], content))
                nc[-1] = {**nc[-1], "cache_control": cache_marker}
                return {**msg, "content": nc}
            return msg

        if new_messages and new_messages[0].get("role") == "system":
            new_messages[0] = _mark(new_messages[0])
        if len(new_messages) >= 3:
            for index in range(len(new_messages) - 2, 0, -1):
                candidate = new_messages[index]
                # _sanitize_messages clears content on assistant tool-call turns,
                # which would wipe any cache_control attached to that message.
                if candidate.get("role") == "assistant" and candidate.get("tool_calls"):
                    continue
                marked = _mark(candidate)
                if marked is not candidate:
                    new_messages[index] = marked
                    break

        new_tools = tools
        if tools:
            new_tools = list(tools)
            for idx in cls._tool_cache_marker_indices(new_tools, direct_tool_count):
                new_tools[idx] = {**new_tools[idx], "cache_control": cache_marker}
        return new_messages, new_tools

    @staticmethod
    def _normalize_tool_call_id(tool_call_id: Any) -> Any:
        """Normalize to a provider-safe 9-char alphanumeric form."""
        if not isinstance(tool_call_id, str):
            return tool_call_id
        if len(tool_call_id) == 9 and tool_call_id.isalnum():
            return tool_call_id
        return hashlib.sha1(tool_call_id.encode()).hexdigest()[:9]

    def _should_normalize_tool_call_ids(self) -> bool:
        """Return True for providers that reject normal OpenAI tool call IDs."""
        return bool(self._spec and self._spec.name == "mistral")

    @staticmethod
    def _coerce_content_to_string(content: Any) -> str | None:
        """Coerce block/list content into plain text for strict string-only APIs."""
        if content is None or isinstance(content, str):
            return content
        text = OpenAICompatProvider._extract_text_content(content)
        if isinstance(text, str) and text:
            return text
        try:
            dumped = json.dumps(content, ensure_ascii=False)
        except Exception:
            dumped = str(content)
        return dumped or "(empty)"

    def _sanitize_messages(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        *,
        preserve_role_alternation: bool = False,
        keep_reasoning_replay: bool = False,
    ) -> list[dict[str, Any]]:
        """Strip non-standard keys, normalize tool_call IDs.

        The reasoning replay payload survives only for the Responses
        conversion (``keep_reasoning_replay=True``); Chat Completions requests
        always drop it.
        """
        sanitized = LLMProvider._sanitize_request_messages(
            messages,
            _RESPONSES_ALLOWED_MSG_KEYS if keep_reasoning_replay else _ALLOWED_MSG_KEYS,
        )
        id_map: dict[str, str] = {}
        pending_tool_ids: dict[str, deque[str]] = {}
        is_deepseek = bool(self._spec and self._spec.name == "deepseek")
        model_name = model or self.default_model
        generation = getattr(self, "generation", None)
        capabilities = self.model_capabilities(
            model_name,
            context_window_tokens=0,
            max_output_tokens=getattr(generation, "max_tokens", None),
        )
        declared_image_support = capabilities.accepts_images
        force_string_content = declared_image_support is False or (
            declared_image_support is None
            and is_deepseek
            and _model_slug(model_name) not in _DEEPSEEK_MULTIMODAL_MODELS
        )
        opencode_deepseek = (
            self._spec is not None
            and self._spec.name in ("opencode", "opencode_zen", "opencode_go")
            and _model_slug(model_name).startswith("deepseek-")
        )
        normalize_tool_ids = self._should_normalize_tool_call_ids()
        strip_reasoning = bool(
            self._spec
            and getattr(self._spec, "strip_history_reasoning_content", False)
        )
        if strip_reasoning:
            for msg in sanitized:
                msg.pop("reasoning_content", None)
        if self._spec and self._spec.name == "gemini":
            sanitized = self._ensure_gemini_thought_signatures(sanitized)

        def map_id(value: Any) -> Any:
            if not isinstance(value, str):
                return value
            if not normalize_tool_ids:
                return value
            return id_map.setdefault(value, self._normalize_tool_call_id(value))

        def unique_tool_id(value: Any, used_ids: set[str], idx: int) -> str:
            if isinstance(value, str) and value:
                base = map_id(value)
            else:
                base = _short_tool_id()
            if not isinstance(base, str) or not base:
                base = _short_tool_id()
            if base not in used_ids:
                return base
            seed = value if isinstance(value, str) and value else base
            salt = 1
            while True:
                candidate = self._normalize_tool_call_id(f"{seed}:{idx}:{salt}")
                if isinstance(candidate, str) and candidate not in used_ids:
                    return candidate
                salt += 1

        def map_tool_result_id(value: Any) -> Any:
            if not isinstance(value, str):
                return value
            queue = pending_tool_ids.get(value)
            if queue:
                mapped = queue.popleft()
                if not queue:
                    pending_tool_ids.pop(value, None)
                return mapped
            return map_id(value)

        for clean in sanitized:
            tool_calls_value = cast(object, clean.get("tool_calls"))
            if isinstance(tool_calls_value, list):
                normalized: list[Any] = []
                used_ids: set[str] = set()
                for idx, tc in enumerate(cast(list[object], tool_calls_value)):
                    if not isinstance(tc, dict):
                        normalized.append(tc)
                        continue
                    tc_clean = dict(cast(dict[str, Any], tc))
                    raw_id = tc_clean.get("id")
                    mapped_id = unique_tool_id(raw_id, used_ids, idx)
                    tc_clean["id"] = mapped_id
                    used_ids.add(mapped_id)
                    if isinstance(raw_id, str) and raw_id:
                        pending_tool_ids.setdefault(raw_id, deque()).append(mapped_id)
                    function = cast(object, tc_clean.get("function"))
                    if isinstance(function, dict):
                        function_clean = dict(cast(dict[str, Any], function))
                        if "arguments" in function_clean:
                            function_clean["arguments"] = tool_arguments_json_for_replay(
                                function_clean.get("arguments")
                            )
                        else:
                            function_clean["arguments"] = "{}"
                        tc_clean["function"] = function_clean
                    normalized.append(tc_clean)
                clean["tool_calls"] = normalized
                if clean.get("role") == "assistant":
                    # Some OpenAI-compatible gateways reject assistant messages
                    # that mix non-empty content with tool_calls.
                    # OpenCode's DeepSeek route requires an empty string here.
                    clean["content"] = "" if opencode_deepseek else None
            if "tool_call_id" in clean and clean["tool_call_id"]:
                clean["tool_call_id"] = map_tool_result_id(clean["tool_call_id"])
            if (
                force_string_content
                and not (clean.get("role") == "assistant" and clean.get("tool_calls"))
            ):
                clean["content"] = self._coerce_content_to_string(clean.get("content"))
        return (
            sanitized
            if preserve_role_alternation
            else self._enforce_role_alternation(sanitized)
        )

    @staticmethod
    def _gemini_thought_signature(tool_call: dict[str, Any]) -> str | None:
        """Return Gemini's thought signature attached to a tool call, if any.

        Gemini's OpenAI-compatible endpoint returns tool calls with an
        ``extra_content`` field: ``{"google": {"thought_signature": "..."}}``.
        nanobot preserves it through the parse -> serialize round-trip so
        replayed calls stay valid. Calls produced by other providers (e.g.
        after a mid-conversation model switch) carry no signature.
        """
        extra = tool_call.get("extra_content")
        if not isinstance(extra, dict):
            return None
        google = cast(dict[str, Any], extra).get("google")
        if not isinstance(google, dict):
            return None
        signature = cast(dict[str, Any], google).get("thought_signature")
        if isinstance(signature, str) and signature:
            return signature
        return None

    def _ensure_gemini_thought_signatures(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Keep migrated tool history wire-valid without losing tool context.

        Gemini requires the first call in each function-call step to carry a
        thought signature. Native parallel calls intentionally leave later
        calls unsigned, so they must remain in their original order. For a
        fully unsigned step imported from another provider, Google documents
        ``skip_thought_signature_validator`` as a last-resort migration value.
        """
        kept: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            calls = msg.get("tool_calls")
            if role != "assistant" or not isinstance(calls, list) or not calls:
                kept.append(msg)
                continue

            call_values = cast(list[object], calls)
            typed_calls = [
                cast(dict[str, Any], tool_call)
                for tool_call in call_values
                if isinstance(tool_call, dict)
            ]
            if not typed_calls:
                if msg.get("content"):
                    clean = dict(msg)
                    clean.pop("tool_calls", None)
                    kept.append(clean)
                continue

            clean_calls = typed_calls
            if self._gemini_thought_signature(typed_calls[0]) is None:
                first = dict(typed_calls[0])
                extra_value = first.get("extra_content")
                extra = dict(cast(dict[str, Any], extra_value)) if isinstance(
                    extra_value, dict
                ) else {}
                google_value = extra.get("google")
                google = dict(cast(dict[str, Any], google_value)) if isinstance(
                    google_value, dict
                ) else {}
                google["thought_signature"] = _GEMINI_SKIP_THOUGHT_SIGNATURE
                extra["google"] = google
                first["extra_content"] = extra
                clean_calls = [first, *typed_calls[1:]]

            if clean_calls != call_values:
                msg = dict(msg)
                msg["tool_calls"] = clean_calls
            kept.append(msg)
        return kept

    # ------------------------------------------------------------------
    # Build kwargs
    # ------------------------------------------------------------------

    def _request_model_name(self, model_name: str) -> str:
        spec = self._spec
        if not spec or "/" not in model_name:
            return model_name
        if spec.strip_model_prefix:
            return model_name.split("/")[-1]

        route_prefixes = getattr(spec, "strip_model_prefixes", ())
        if not isinstance(route_prefixes, tuple) or not route_prefixes:
            return model_name
        typed_route_prefixes = cast(tuple[str, ...], route_prefixes)
        model_prefix, routed_model = model_name.split("/", 1)
        model_prefix_key = _provider_prefix_key(model_prefix)
        if any(
            _provider_prefix_key(prefix) == model_prefix_key
            for prefix in typed_route_prefixes
        ):
            return routed_model
        return model_name

    def _chat_completions_output_cap(
        self,
        model_name: str,
        max_tokens: int,
        *,
        auxiliary: bool = False,
    ) -> int | None:
        """Return the Chat Completions output cap, or None to use the provider default.

        OpenAI reasoning models get no automatic cap, as in Codex and OpenCode.
        Other models keep a bounded automatic cap because their output limits are
        unknown here and strict providers reject a cap above the model maximum.
        Auxiliary source-summary requests always carry their bounded cap.
        """
        if auxiliary or self.generation.max_tokens_explicit:
            return max(1, max_tokens)
        if _is_openai_reasoning_model(model_name):
            return None
        return max(1, min(max_tokens, CHAT_COMPLETIONS_AUTO_OUTPUT_CAP))

    @staticmethod
    def _supports_temperature(
        model_name: str,
        reasoning_effort: str | None = None,
    ) -> bool:
        """Return True when the model accepts a temperature parameter.

        Kimi K3 uses a fixed temperature that should be omitted. GPT-5 family
        and reasoning models (o1/o3/o4) reject temperature when
        reasoning_effort is set to anything other than ``"none"``.
        """
        if _model_slug(model_name) == _KIMI_K3_MODEL:
            return False
        if reasoning_effort and reasoning_effort.lower() != "none":
            return False
        name = model_name.lower()
        return not any(token in name for token in ("gpt-5", "o1", "o3", "o4"))

    def _build_kwargs(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str | None,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str | None,
        tool_choice: str | dict[str, Any] | None,
        *,
        preserve_message_roles: bool = False,
        direct_tool_count: int | None = None,
        auxiliary: bool = False,
    ) -> dict[str, Any]:
        model_name = model or self.default_model
        spec = self._spec
        messages = self._sanitize_empty_content(messages)

        if spec and spec.supports_prompt_caching:
            if any(model_name.lower().startswith(k) for k in ("anthropic/", "claude")):
                messages, tools = self._apply_cache_control(messages, tools, direct_tool_count)

        model_name = self._request_model_name(model_name)

        if reasoning_effort is not None and self.provider_name == "local_manager":
            from kohaku.providers.model_catalog import peek_discovered_reasoning_efforts

            if levels := peek_discovered_reasoning_efforts(self.provider_name, model_name):
                requested_effort = reasoning_effort.lower()
                reasoning_effort = next(
                    (level for level in levels if level.lower() == requested_effort), None
                )

        if (
            spec is not None
            and spec.name in ("opencode", "opencode_zen", "opencode_go")
            and _model_slug(model_name).startswith("minimax-")
        ):
            raise ValueError(
                "OpenCode MiniMax models use the Anthropic-style /messages endpoint; "
                "they cannot be sent through the OpenAI-compatible chat transport."
            )

        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": self._sanitize_messages(
                messages,
                model_name,
                preserve_role_alternation=preserve_message_roles,
            ),
        }

        # GPT-5 and reasoning models (o1/o3/o4) reject temperature when
        # reasoning_effort is active.  Only include it when safe.
        if self._supports_temperature(model_name, reasoning_effort):
            kwargs["temperature"] = temperature

        output_cap = self._chat_completions_output_cap(model_name, max_tokens, auxiliary=auxiliary)
        if output_cap is not None:
            uses_completion_field = (
                spec and getattr(spec, "supports_max_completion_tokens", False)
            ) or _requires_max_completion_tokens(model_name)
            kwargs["max_completion_tokens" if uses_completion_field else "max_tokens"] = (
                output_cap
            )

        if spec:
            model_lower = model_name.lower()
            for pattern, overrides in spec.model_overrides:
                if pattern in model_lower:
                    kwargs.update(overrides)
                    break

        # Moonshot selects the only valid temperature from the K2.5/K2.6 thinking mode:
        # 1.0 when enabled and 0.6 when disabled. Omitting the parameter lets the API
        # apply the matching value for both its default and explicit thinking controls.
        if (
            spec
            and spec.name == "moonshot"
            and _model_slug(model_name) in _KIMI_SERVER_MANAGED_TEMPERATURE_MODELS
        ):
            kwargs.pop("temperature", None)

        # Normalize reasoning_effort into a semantic form (OpenAI vocab)
        # used for internal decisions, and a wire form actually sent out.
        # "minimum" is accepted as a DashScope-native alias for "minimal".
        semantic_effort: str | None = None
        if isinstance(reasoning_effort, str):
            semantic_effort = reasoning_effort.lower()
            if semantic_effort == "minimum":
                semantic_effort = "minimal"

        wire_effort = reasoning_effort
        slug = _model_slug(model_name)
        if slug == _KIMI_K3_MODEL and semantic_effort is not None:
            # K3 always reasons and currently accepts only the top-level
            # reasoning_effort="max". Preserve disabled/default semantics by
            # omitting the field; normalize older enabled presets to "max" so
            # switching from a K2.x model does not send an unsupported value.
            if semantic_effort in ("none", "minimal"):
                wire_effort = None
            else:
                semantic_effort = "max"
                wire_effort = "max"
        if spec and spec.name == "dashscope" and semantic_effort == "minimal":
            # DashScope accepts none/minimum/low/medium/high/xhigh; "minimal" 400s.
            wire_effort = "minimum"

        # Magistral and other providers where reasoning is implicit reject the
        # reasoning_effort kwarg entirely. Strip it before the remap so we don't
        # accidentally send "none"/"high" to a model that always reasons.
        strip_effort = False
        if spec and getattr(spec, "implicit_reasoning_models", ()):
            model_lower = model_name.lower()
            strip_effort = any(
                pat in model_lower for pat in spec.implicit_reasoning_models
            )

        # Some providers accept a constrained reasoning_effort vocabulary
        # (Mistral: only "high"/"none"). Remap from OpenAI vocab to the
        # provider's accepted set; an empty mapped value means "omit".
        if (
            not strip_effort
            and spec
            and getattr(spec, "reasoning_effort_remap", ())
            and isinstance(semantic_effort, str)
        ):
            remap = dict(spec.reasoning_effort_remap)
            mapped = remap.get(semantic_effort)
            if mapped is not None:
                wire_effort = mapped or None
                semantic_effort = mapped or "none"

        if strip_effort:
            wire_effort = None
        elif wire_effort and semantic_effort != "none":
            kwargs["reasoning_effort"] = wire_effort

        # Only send thinking controls when reasoning_effort is explicit so
        # omitting the config preserves each provider's default.
        if reasoning_effort is not None:
            thinking_enabled = semantic_effort not in ("none", "minimal")
            for thinking_style in _thinking_styles_for(spec, model_name):
                if not thinking_enabled and slug in _KIMI_ALWAYS_THINKING_MODELS:
                    continue
                extra = _thinking_extra_body(thinking_style, thinking_enabled)
                if extra:
                    kwargs.setdefault("extra_body", {}).update(extra)
            gateway_style = getattr(spec, "gateway_reasoning_style", "") if spec else ""
            if (
                gateway_style
                and _model_thinking_style(model_name)
                and (thinking_enabled or slug not in _KIMI_ALWAYS_THINKING_MODELS)
            ):
                extra = _gateway_reasoning_extra_body(gateway_style, semantic_effort)
                if extra:
                    kwargs.setdefault("extra_body", {}).update(extra)

            # Moonshot rejects requests that carry both 'reasoning_effort'
            # and the native 'thinking' param.  We already expressed the
            # user's intent via the provider-native shape, so drop the
            # redundant wire-level kwarg.  Only kimi models need this —
            # Xiaomi's API accepts both params.
            if slug in _KIMI_THINKING_MODELS:
                kwargs.pop("reasoning_effort", None)

        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        elif tool_choice == "none":
            kwargs["tool_choice"] = "none"

        # Backfill reasoning_content="" on assistants missing it: DeepSeek
        # thinking mode rejects history otherwise (#3554, #3584); "" reads
        # as "no thinking that turn". DeepSeek-V4/reasoner reason natively,
        # so backfill even without explicit reasoning_effort.
        explicit_thinking = (
            reasoning_effort is not None
            and semantic_effort not in ("none", "minimal")
            and (
                (spec and spec.thinking_style)
                or _model_thinking_style(model_name)
            )
        )
        implicit_deepseek_thinking = (
            spec is not None
            and spec.name in ("deepseek", "opencode", "opencode_zen", "opencode_go")
            and semantic_effort not in ("none", "minimal", "minimum")
            and any(t in model_name.lower() for t in ("deepseek-v4", "deepseek-reasoner"))
        )
        if explicit_thinking or implicit_deepseek_thinking:
            for msg in kwargs["messages"]:
                if msg.get("role") == "assistant" and "reasoning_content" not in msg:
                    msg["reasoning_content"] = ""

        # Merge user-configured extra_body last so ordinary fields can override
        # provider defaults. Keep configured tools at the top level: the SDK
        # otherwise lets extra_body.tools replace nanobot's generated functions.
        if self._extra_body:
            kwargs = _merge_chat_extra_body(kwargs, self._extra_body)

        return kwargs

    @staticmethod
    def json_values_equal(left: object, right: object) -> bool:
        try:
            return json.dumps(
                left,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            ) == json.dumps(
                right,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        except (TypeError, ValueError, UnicodeError):
            return False

    def _prepare_chat_request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str | None,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str | None,
        tool_choice: str | dict[str, Any] | None,
        *,
        stream: bool,
        provider_context: ProviderCallContext | None = None,
        timeout: float | None = None,
    ) -> tuple[dict[str, Any], dict[str, object]]:
        """Return detached SDK arguments and the JSON body the SDK actually sends."""
        if provider_context is not None and provider_context.native_compaction is not None:
            # A compaction item is Responses-only; Chat Completions would drop it
            # together with the history it replaces.
            raise ProviderRequestRejected(reason="native_compaction_route_mismatch")
        kwargs = self._build_kwargs(
            messages,
            tools,
            model,
            max_tokens,
            temperature,
            reasoning_effort,
            tool_choice,
            preserve_message_roles=(
                provider_context is not None
                and provider_context.source_summary_mode == "prefix"
            ),
            direct_tool_count=provider_context.direct_tool_count if provider_context else None,
            auxiliary=is_auxiliary_request(provider_context),
        )
        session_id = provider_context.session_id if provider_context is not None else None
        if self.supports_prompt_cache_key and session_id:
            kwargs["prompt_cache_key"] = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
        canonical_summary = (
            provider_context is not None
            and provider_context.source_summary_mode == "canonical"
        )
        if canonical_summary:
            kwargs.pop("tools", None)
            kwargs.pop("tool_choice", None)
        if stream and self._spec and self._spec.name == "zhipu" and tools:
            kwargs.setdefault("extra_body", {})["tool_stream"] = True
        if stream:
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}

        raw_extra_body = kwargs.get("extra_body")
        extra_body: dict[str, Any] | None
        if raw_extra_body is None:
            extra_body = None
        elif isinstance(raw_extra_body, dict):
            if any(
                not isinstance(key, str)
                for key in cast(dict[object, object], raw_extra_body)
            ):
                raise ProviderRequestRejected(reason="invalid_request_envelope")
            extra_body = cast(dict[str, Any], raw_extra_body)
        else:
            raise ProviderRequestRejected(reason="invalid_request_envelope")
        if canonical_summary and extra_body is not None:
            extra_body = deepcopy(extra_body)
            for field_name in ("tools", "tool_choice", "functions", "function_call"):
                extra_body.pop(field_name, None)
            kwargs["extra_body"] = extra_body
        if (
            self.policy.request_accounting
            is RequestAccountingPolicy.ESTIMATED_COMPAT
            and provider_context is not None
            and (
                provider_context.request_limits is not None
                or provider_context.source_summary_mode is not None
            )
            and extra_body is not None
        ):
            for field_name in ("model", "messages"):
                if field_name in extra_body and not self.json_values_equal(
                    extra_body[field_name], kwargs.get(field_name),
                ):
                    raise GovernedRequestConflictError(field_name)

        try:
            sdk_kwargs = deepcopy(kwargs)
            effective_body: dict[str, object] = {
                key: deepcopy(value)
                for key, value in kwargs.items()
                if key not in {"timeout", "extra_headers", "extra_query", "extra_body"}
            }
            if extra_body is not None:
                effective_body.update(deepcopy(extra_body))
            if timeout is not None:
                sdk_kwargs["timeout"] = timeout
        except Exception as exc:
            raise ProviderRequestRejected(reason="invalid_request_envelope") from exc
        return sdk_kwargs, effective_body

    @staticmethod
    def _mapping_digest(value: object) -> str:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _local_scope_binding(self) -> str:
        client = self._client
        client_headers = getattr(client, "default_headers", None) if client is not None else None
        client_query = getattr(client, "_custom_query", None) if client is not None else None
        timeout = getattr(client, "timeout", None) if client is not None else None
        http_client = getattr(client, "_client", None) if client is not None else None
        header_values: list[tuple[str, str]] = []
        if isinstance(client_headers, Mapping):
            for key, value in cast(Mapping[object, object], client_headers).items():
                if not isinstance(key, str):
                    continue
                value_type = type(value)
                # The SDK builds a new Omit sentinel on each default_headers read;
                # its repr contains an address and is not part of the wire scope.
                rendered = (
                    "<sdk-omitted>"
                    if value_type.__name__ == "Omit"
                    and value_type.__module__.startswith("openai")
                    else str(value)
                )
                header_values.append((key.lower(), rendered))

        query_scope: dict[str, object] = {}
        if isinstance(client_query, Mapping):
            for key, value in cast(Mapping[object, object], client_query).items():
                if isinstance(key, str):
                    query_scope[key] = self._scope_value(value)

        timeout_values: dict[str, object] = {}
        for name in ("connect", "read", "write", "pool"):
            value = getattr(timeout, name, None)
            if value is None or isinstance(value, (str, int, float, bool)):
                timeout_values[name] = value
            else:
                timeout_values[name] = {
                    "type": f"{type(value).__module__}.{type(value).__qualname__}",
                    "identity": id(value),
                }

        client_api_key = getattr(client, "api_key", None) if client is not None else None
        client_base_url = getattr(client, "base_url", None) if client is not None else None
        client_max_retries = (
            getattr(client, "max_retries", None) if client is not None else None
        )
        return self._mapping_digest({
            "provider": self.provider_name,
            "endpoint": self._effective_base,
            "credential": self._api_key_for_client,
            "headers": self._default_headers,
            "query": self._extra_query,
            "policy": self._request_budget_policy,
            "sdk_client": {
                "instance": id(client) if client is not None else None,
                "http_instance": id(http_client) if http_client is not None else None,
                "api_key": str(client_api_key) if client_api_key is not None else None,
                "base_url": str(client_base_url) if client_base_url is not None else "",
                "headers": sorted(header_values),
                "query": query_scope,
                "timeout": timeout_values,
                "max_retries": (
                    client_max_retries
                    if client_max_retries is None
                    or isinstance(client_max_retries, (str, int, float, bool))
                    else str(client_max_retries)
                ),
            },
        })

    @classmethod
    def _scope_value(cls, value: object) -> object:
        """Normalize SDK query data into a private, hashable scope value."""
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        value_type = type(value)
        value_identity = id(value)
        value_repr = repr(value)
        if isinstance(value, Mapping):
            result: dict[str, object] = {}
            mapping = cast(Mapping[object, object], value)
            for key, item in mapping.items():
                if not isinstance(key, str):
                    return {
                        "opaque_mapping": f"{value_type.__module__}.{value_type.__qualname__}",
                        "identity": value_identity,
                        "repr": value_repr,
                    }
                result[key] = cls._scope_value(item)
            return result
        if isinstance(value, (list, tuple)):
            items = cast(Iterable[object], value)
            return [cls._scope_value(item) for item in items]
        return {
            "opaque_value": f"{value_type.__module__}.{value_type.__qualname__}",
            "identity": value_identity,
            "repr": value_repr,
        }

    @staticmethod
    def _limits_binding(limits: ProviderRequestLimits | None) -> str:
        return OpenAICompatProvider._mapping_digest(
            None if limits is None else {
                "total": limits.total_tokens,
                "reserve": limits.completion_reserve_tokens,
                "safety": limits.safety_buffer_tokens,
                "model_window": limits.model_context_window_tokens,
            },
        )

    def _local_envelope_binding(
        self,
        body: dict[str, object],
        limits: ProviderRequestLimits | None,
    ) -> str:
        envelope = {key: value for key, value in body.items() if key != "messages"}
        limits_view = None if limits is None else {
            "total": limits.total_tokens,
            "reserve": limits.completion_reserve_tokens,
            "safety": limits.safety_buffer_tokens,
            "model_window": limits.model_context_window_tokens,
        }
        return self._mapping_digest({
            "endpoint": self._effective_base,
            "provider": self.provider_name,
            "policy": self._request_budget_policy,
            "limits": limits_view,
            "body": envelope,
        })

    def _apply_local_usage_anchor(
        self,
        measurement: TransportMeasurement,
        body: dict[str, object],
        provider_context: ProviderCallContext | None,
        *,
        identity: TransportIdentity,
    ) -> TransportMeasurement:
        if (
            not self.supports_usage_anchor
            or provider_context is None
            or type(provider_context.local_usage_anchor) is not LocalUsageAnchor
        ):
            return measurement
        anchor = provider_context.local_usage_anchor
        receipt = anchor.receipt
        limits = provider_context.request_limits
        if (
            type(receipt) is not LocalRequestUsageReceipt
            or type(measurement) is not TransportMeasurement
            or type(anchor.prompt_tokens) is not int
            or anchor.prompt_tokens <= 0
            or receipt.provider_scope != self._local_scope_binding()
            or receipt.model != identity.model
            or receipt.envelope_binding != self._local_envelope_binding(body, limits)
            or receipt.limits_binding != self._limits_binding(limits)
        ):
            return measurement
        raw_messages = body.get("messages")
        if not isinstance(raw_messages, list):
            return measurement
        current = cast(list[object], raw_messages)
        if any(
            not isinstance(row, dict)
            or any(not isinstance(key, str) for key in cast(dict[object, object], row))
            for row in current
        ):
            return measurement
        message_rows = cast(list[dict[str, object]], current)
        if len(message_rows) < len(receipt.messages):
            return measurement
        if message_rows[:len(receipt.messages)] != list(receipt.messages):
            return measurement
        prior_instructions = [
            row for row in receipt.messages if row.get("role") in {"system", "developer"}
        ]
        current_instructions = [
            row for row in message_rows if row.get("role") in {"system", "developer"}
        ]
        if current_instructions != prior_instructions:
            return measurement
        appended: list[dict[str, object]] = message_rows[len(receipt.messages):]
        if not appended:
            return measurement
        # The assistant message right after the anchored prefix is the reply the
        # anchor's output_tokens already measured: add the part of it that becomes
        # input once and estimate only what follows, so the reply is never counted
        # twice. Chat Completions bodies never replay reasoning, so reported
        # reasoning tokens are dropped from that reply.
        first_is_response = (
            type(anchor.output_tokens) is int
            and anchor.output_tokens > 0
            and appended[0].get("role") == "assistant"
        )
        delta_messages = appended[1:] if first_is_response else appended
        delta_tokens = 0
        if delta_messages:
            try:
                delta = measure_finalized_request(
                    identity,
                    {"model": identity.model, "messages": deepcopy(delta_messages)},
                    ProviderRequestLimits(total_tokens=2_147_483_647, safety_buffer_tokens=0),
                    completion_reserve_tokens=0,
                    policy=self._request_budget_policy,
                    max_request_bytes=self.policy.max_request_bytes,
                )
            except (TypeError, ValueError, UnicodeError):
                return measurement
            delta_tokens = delta.input_tokens
        floor = anchor.prompt_tokens + delta_tokens
        if first_is_response:
            floor += anchored_response_input_tokens(
                appended[0],
                output_tokens=anchor.output_tokens,
                reasoning_tokens=anchor.reasoning_tokens,
            )
        if floor <= measurement.input_tokens:
            return measurement
        return replace(
            measurement,
            input_tokens=floor,
            source="reported_anchor_plus_estimated_delta",
        )

    def _measure_local_body(
        self,
        body: dict[str, object],
        *,
        transport: str,
        model: str | None,
        provider_context: ProviderCallContext | None,
        completion_reserve_tokens: int | None = None,
    ) -> TransportMeasurement:
        selected_model = model or self.get_default_model()
        limits = provider_context.request_limits if provider_context is not None else None
        try:
            from kohaku.providers.registry import find_by_name

            spec = find_by_name(self.provider_name)
            if spec is not None and limits is not None:
                candidate = next((
                    item.context_window for item in spec.builtin_models
                    if item.context_window is not None
                    and (item.id == selected_model or selected_model.endswith(f"/{item.id}"))
                ), None)
                if candidate is not None:
                    limits = limits.for_model_window(candidate)
        except Exception:
            pass
        identity = TransportIdentity(self.provider_name, transport, selected_model)
        self._validate_auxiliary_output_cap(
            body,
            provider_context,
            completion_reserve_tokens,
        )
        try:
            measurement = measure_finalized_request(
                identity,
                body,
                limits,
                completion_reserve_tokens=completion_reserve_tokens,
                policy=self._request_budget_policy,
                max_request_bytes=self.policy.max_request_bytes,
                capabilities=self.model_capabilities(
                    selected_model,
                    context_window_tokens=(
                        limits.effective_total_tokens if limits is not None else 0
                    ),
                    max_output_tokens=(
                        completion_reserve_tokens
                        if completion_reserve_tokens is not None
                        else limits.completion_reserve_tokens if limits is not None else None
                    ),
                ),
            )
        except (TypeError, ValueError, UnicodeError) as exc:
            raise ProviderRequestRejected(reason="invalid_request_envelope") from exc
        measurement = self._apply_local_usage_anchor(
            measurement,
            body,
            provider_context,
            identity=identity,
        )
        if measurement.measured_bytes is not None:
            byte_limit = self._request_byte_limit()
            if measurement.measured_bytes > byte_limit:
                raise RequestPayloadBytesExceeded(
                    measurement.measured_bytes,
                    byte_limit,
                )
        return measurement

    def _request_byte_limit(self) -> int:
        if self.policy.request_accounting is not RequestAccountingPolicy.ESTIMATED_COMPAT:
            raise ValueError("request byte ceiling requires estimated compatibility")
        return (
            self.policy.max_request_bytes
            or DEFAULT_ESTIMATED_COMPAT_MAX_REQUEST_BYTES
        )

    @staticmethod
    def _validate_auxiliary_output_cap(
        body: dict[str, Any],
        provider_context: ProviderCallContext | None,
        completion_reserve_tokens: int | None,
    ) -> None:
        if provider_context is None or provider_context.source_summary_mode is None:
            return
        allowed_caps: list[int] = []
        for bound in (
            completion_reserve_tokens,
            (
                provider_context.request_limits.completion_reserve_tokens
                if provider_context.request_limits is not None
                else None
            ),
        ):
            if bound is None:
                continue
            if type(bound) is not int or bound < 0:
                raise ProviderRequestRejected(reason="unsupported_auxiliary_envelope")
            allowed_caps.append(bound)
        total = (
            provider_context.request_limits.effective_total_tokens
            if provider_context.request_limits is not None
            else provider_context.context_window_tokens
        )
        if not allowed_caps or (
            total is not None and max(allowed_caps) > total
        ):
            raise ProviderRequestRejected(reason="unsupported_auxiliary_envelope")
        effective_caps: list[int] = []
        for name in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
            if name not in body:
                continue
            value = body[name]
            if type(value) is not int or value < 0:
                raise ProviderRequestRejected(reason="unsupported_auxiliary_envelope")
            effective_caps.append(value)
        inference_value = body.get("inferenceConfig")
        if isinstance(inference_value, dict):
            inference = cast(dict[str, Any], inference_value)
        else:
            inference = None
        if inference is not None and "maxTokens" in inference:
            value = inference["maxTokens"]
            if type(value) is not int or value < 0:
                raise ProviderRequestRejected(reason="unsupported_auxiliary_envelope")
            effective_caps.append(value)
        output_value = body.get("output")
        if isinstance(output_value, dict):
            output = cast(dict[str, Any], output_value)
        else:
            output = None
        if output is not None and "max_tokens" in output:
            value = output["max_tokens"]
            if type(value) is not int or value < 0:
                raise ProviderRequestRejected(reason="unsupported_auxiliary_envelope")
            effective_caps.append(value)
        if not effective_caps or max(effective_caps) > min(allowed_caps):
            raise ProviderRequestRejected(reason="unsupported_auxiliary_envelope")

    def validate_finalized_request(
        self,
        body: dict[str, Any],
        *,
        transport: str,
        model: str | None,
        provider_context: ProviderCallContext | None = None,
        completion_reserve_tokens: int | None = None,
        policy: RequestBudgetPolicy = "strict",
    ) -> TransportMeasurement | None:
        self._validate_auxiliary_output_cap(
            body,
            provider_context,
            completion_reserve_tokens,
        )
        if (
            self.policy.request_accounting
            is not RequestAccountingPolicy.ESTIMATED_COMPAT
            or policy != RequestAccountingPolicy.ESTIMATED_COMPAT.value
        ):
            return super().validate_finalized_request(
                body,
                transport=transport,
                model=model,
                provider_context=provider_context,
                completion_reserve_tokens=completion_reserve_tokens,
                policy=policy,
            )
        try:
            measurement = self._measure_local_body(
                cast(dict[str, object], body),
                transport=transport,
                model=model,
                provider_context=provider_context,
                completion_reserve_tokens=completion_reserve_tokens,
            )
        except ValueError as exc:
            raise ProviderRequestRejected(reason="invalid_request_envelope") from exc
        if not measurement.fits:
            limits = provider_context.request_limits if provider_context is not None else None
            if (
                (provider_context is None or provider_context.source_summary_mode is None)
                and is_soft_admissible_measurement(measurement, limits)
            ):
                return measurement
            raise FinalizedRequestBudgetExceeded(
                measurement,
                reason="local_estimated_admission",
            )
        return measurement

    @staticmethod
    def _backend_context_overflow(exc: Exception) -> BackendContextOverflow | None:
        response = getattr(exc, "response", None)
        raw_status = getattr(exc, "status_code", None)
        if raw_status is None and response is not None:
            raw_status = getattr(response, "status_code", None)
        if isinstance(raw_status, bool) or raw_status != 400:
            return None

        payload: object = getattr(exc, "body", None)
        if payload is None:
            payload = getattr(exc, "doc", None)
        if payload is None and response is not None:
            response_json = getattr(response, "json", None)
            if callable(response_json):
                try:
                    payload = response_json()
                except Exception:
                    payload = getattr(response, "text", None)
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except (TypeError, ValueError):
                return None
        if not isinstance(payload, dict):
            return None

        outer = cast(dict[object, object], payload)
        data: dict[object, object] = outer
        nested = outer.get("error")
        if isinstance(nested, dict):
            data = cast(dict[object, object], nested)
            for key in ("code", "type", "n_prompt_tokens", "n_ctx"):
                if key in outer and key in data and outer[key] != data[key]:
                    return None

        code = data.get("code")
        error_type = data.get("type")
        prompt_tokens = data.get("n_prompt_tokens")
        context_tokens = data.get("n_ctx")
        if (
            isinstance(code, bool)
            or not isinstance(code, int)
            or code != 400
            or error_type != "exceed_context_size_error"
            or isinstance(prompt_tokens, bool)
            or not isinstance(prompt_tokens, int)
            or prompt_tokens <= 0
            or isinstance(context_tokens, bool)
            or not isinstance(context_tokens, int)
            or context_tokens <= 0
            or prompt_tokens < context_tokens
        ):
            return None
        return BackendContextOverflow(
            status_code=400,
            code=400,
            n_prompt_tokens=prompt_tokens,
            n_ctx=context_tokens,
        )

    @staticmethod
    def _record_transport_attempt(
        provider_context: ProviderCallContext | None,
    ) -> None:
        record_transport_attempt(provider_context)

    @staticmethod
    def _stream_timeout_budget(
        provider_context: ProviderCallContext | None,
        default_idle_timeout: float,
        *,
        idle_deadline_monotonic: float | None = None,
    ) -> tuple[float, str]:
        """Bound one header/chunk wait by idle policy and the shared deadline."""
        idle_timeout = default_idle_timeout
        has_summary_policy = (
            provider_context is not None
            and provider_context.source_summary_mode is not None
        )
        if provider_context is not None:
            configured_idle = provider_context.stream_idle_timeout_seconds
            if (
                isinstance(configured_idle, (int, float))
                and not isinstance(configured_idle, bool)
                and math.isfinite(configured_idle)
                and configured_idle > 0
            ):
                idle_timeout = float(configured_idle)
        idle_reason = "summary_idle_timeout" if has_summary_policy else "timeout"
        operation_deadline = (
            provider_context.request_deadline_monotonic
            if provider_context is not None
            else None
        )
        if idle_deadline_monotonic is not None:
            now = time.monotonic()
            idle_remaining = max(0.0, idle_deadline_monotonic - now)
            if operation_deadline is None:
                return idle_remaining, idle_reason
            operation_remaining = max(0.0, operation_deadline - now)
            if operation_deadline <= idle_deadline_monotonic:
                return operation_remaining, (
                    "summary_overall_timeout" if has_summary_policy else "timeout"
                )
            return idle_remaining, idle_reason
        if operation_deadline is None:
            return idle_timeout, idle_reason
        remaining = operation_deadline - time.monotonic()
        if remaining <= 0:
            return 0.0, "summary_overall_timeout" if has_summary_policy else "timeout"
        if remaining <= idle_timeout:
            return remaining, "summary_overall_timeout" if has_summary_policy else "timeout"
        return idle_timeout, idle_reason

    @staticmethod
    async def _close_sdk_stream(
        stream_iter: AsyncIterator[Any] | None,
        response: object | None,
        *,
        additional_iterators: tuple[AsyncIterator[Any], ...] = (),
        preserve_active_error: bool,
        deadline_monotonic: float | None,
    ) -> None:
        """Close iterator and response once without masking the active outcome."""
        closed: set[int] = set()
        targets: list[object] = [*additional_iterators]
        if stream_iter is not None:
            targets.insert(0, stream_iter)
        if response is not None:
            targets.append(response)
        for target in targets:
            if target is None or id(target) in closed:
                continue
            closed.add(id(target))
            close = getattr(target, "aclose", None) or getattr(target, "close", None)
            if not callable(close):
                continue
            try:
                result = close()
                if inspect.isawaitable(result):
                    task = asyncio.ensure_future(result)
                    grace_seconds = 0.25
                    if deadline_monotonic is not None:
                        grace_seconds = min(
                            grace_seconds,
                            max(0.0, deadline_monotonic - time.monotonic()),
                        )
                    try:
                        done, _pending = await asyncio.wait(
                            {task},
                            timeout=grace_seconds,
                        )
                    except asyncio.CancelledError:
                        task.cancel()
                        task.add_done_callback(OpenAICompatProvider._consume_close_task)
                        if preserve_active_error:
                            continue
                        raise
                    if task not in done:
                        task.cancel()
                        task.add_done_callback(OpenAICompatProvider._consume_close_task)
                    else:
                        OpenAICompatProvider._consume_close_task(task)
            except asyncio.CancelledError:
                if preserve_active_error:
                    continue
                raise
            except BaseException:
                # Close errors never replace the provider result.
                continue

    @staticmethod
    def _consume_close_task(task: asyncio.Future[object]) -> None:
        try:
            task.exception()
        except BaseException:
            return

    def _make_local_usage_receipt(
        self,
        body: dict[str, object],
        provider_context: ProviderCallContext | None,
    ) -> LocalRequestUsageReceipt | None:
        if not self.supports_usage_anchor:
            return None
        messages = body.get("messages")
        model = body.get("model")
        if (
            not isinstance(messages, list)
            or any(
                not isinstance(item, dict)
                or any(not isinstance(key, str) for key in cast(dict[object, object], item))
                for item in cast(list[object], messages)
            )
            or not isinstance(model, str)
        ):
            return None
        try:
            return LocalRequestUsageReceipt(
                provider_scope=self._local_scope_binding(),
                envelope_binding=self._local_envelope_binding(
                    body,
                    provider_context.request_limits if provider_context is not None else None,
                ),
                model=model,
                limits_binding=self._limits_binding(
                    provider_context.request_limits if provider_context is not None else None,
                ),
                messages=tuple(deepcopy(cast(list[dict[str, object]], messages))),
            )
        except (TypeError, ValueError, UnicodeError):
            return None

    def preview_request_budget(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str | None,
        generation: GenerationSettings,
        provider_context: ProviderCallContext,
        stream: bool,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> PreparedRequestBudgetPreview | None:
        messages, prepared_context = self._prepare_local_tool_image_batch(
            messages,
            provider_context,
        )
        assert prepared_context is not None
        provider_context = prepared_context
        if not self.supports_source_summary:
            return None
        if self._should_use_responses_api(model, generation.reasoning_effort):
            return None
        sdk_kwargs, body = self._prepare_chat_request(
            messages,
            tools,
            model,
            generation.max_tokens,
            generation.temperature,
            generation.reasoning_effort,
            tool_choice,
            stream=stream,
            provider_context=provider_context,
        )
        transport = (
            "openai_chat_completions_stream" if stream else "openai_chat_completions"
        )
        measurement = self._measure_local_body(
            body,
            transport=transport,
            model=str(body.get("model") or ""),
            provider_context=provider_context,
            completion_reserve_tokens=generation.max_tokens,
        )
        raw_messages = body.get("messages")
        raw_tools = body.get("tools")
        if not isinstance(raw_messages, list) or any(
            not isinstance(item, dict) for item in cast(list[object], raw_messages)
        ):
            raise ProviderRequestRejected(reason="invalid_request_envelope")
        if raw_tools is not None and (
            not isinstance(raw_tools, list)
            or any(not isinstance(item, dict) for item in cast(list[object], raw_tools))
        ):
            raise ProviderRequestRejected(reason="invalid_request_envelope")
        return PreparedRequestBudgetPreview(
            measurement=measurement,
            envelope_binding=self._local_envelope_binding(
                body,
                provider_context.request_limits,
            ),
            converted_messages=tuple(deepcopy(cast(list[dict[str, object]], raw_messages))),
            converted_tools=(
                tuple(deepcopy(cast(list[dict[str, object]], raw_tools)))
                if isinstance(raw_tools, list)
                else None
            ),
            effective_body=deepcopy(body),
            sdk_kwargs=cast(dict[str, object], sdk_kwargs),
            route=PreparedRequestRoute(
                purpose=(
                    "source_summary"
                    if provider_context.source_summary_mode is not None
                    else "main"
                ),
                provider=measurement.identity.provider,
                model=measurement.identity.model,
                transport=measurement.identity.transport,
                accounting_policy=measurement.policy,
                context_window_tokens=measurement.total_limit_tokens,
                completion_reserve_tokens=measurement.completion_reserve_tokens,
                native_compaction=self.supports_native_compaction(model),
                envelope_binding=self._local_envelope_binding(
                    body,
                    provider_context.request_limits,
                ),
            ),
        )

    def native_tool_search_for_model(self, model: str | None) -> bool:
        model_name = self._request_model_name(model or self.default_model).lower()
        version = re.match(r"gpt-(\d+)(?:\.(\d+))?(?:-|$)", model_name)
        return bool(
            self.supports_native_tool_search and version
            and (int(version[1]), int(version[2] or 0)) >= (5, 4)
        )

    def _should_use_responses_api(
        self,
        model: str | None,
        reasoning_effort: str | None,
    ) -> bool:
        """Choose Responses for providers/models that explicitly support it."""
        if self._api_type == "chat_completions":
            return False
        spec_name = self._spec.name if self._spec is not None else None
        model_name = self._request_model_name(model or self.default_model).lower()
        supported_models = {
            supported.lower()
            for supported in getattr(self._spec, "responses_models", ())
        }
        model_responses = any(
            model_name == supported or model_name.endswith(f"/{supported}")
            for supported in supported_models
        )
        provider_responses = spec_name in ("openai", "github_copilot")
        if not provider_responses and not model_responses:
            return False
        if self._responses_is_required():
            # Explicit Responses-only request fields are mandatory; do not
            # consult the circuit breaker or fall back to Chat Completions.
            return True
        if provider_responses and (self._spec is None or self._spec.name != "github_copilot"):
            if not _is_direct_openai_base(self._effective_base):
                return False

        wants = False
        if model_responses:
            wants = True
        elif reasoning_effort and reasoning_effort.lower() != "none":
            wants = True
        elif any(token in model_name for token in ("gpt-5", "o1", "o3", "o4")):
            wants = True
        if not wants:
            return False

        return self._responses_circuit_allows_probe(model, reasoning_effort)

    def _responses_is_required(self) -> bool:
        return self._api_type == "responses" or self._hosted_web_search_enabled()

    def _hosted_web_search_enabled(self) -> bool:
        extra_body = getattr(self, "_extra_body", {})
        configured_tools = extra_body.get("tools")
        if "tools" in extra_body:
            return isinstance(configured_tools, list) and any(
                _is_hosted_web_search_tool(tool)
                for tool in cast(list[object], configured_tools)
            )
        return bool(
            self._spec
            and any(
                _is_hosted_web_search_type(tool_type)
                for tool_type in getattr(self._spec, "responses_default_tools", ())
            )
        )

    def _responses_state_provider(self) -> str:
        spec_name = self._spec.name if self._spec is not None else "custom"
        effective_base = self._effective_base or "https://api.openai.com/v1"
        return f"openai_compat:{spec_name}:{effective_base.rstrip('/')}"

    def _responses_state_model(self, model: str | None) -> str:
        return self._request_model_name(model or self.default_model)

    def _preserves_responses_reasoning(self) -> bool:
        """True for routes that replay plain-text reasoning (DeepSeek), not encrypted items."""
        return bool(self._spec and self._spec.name == "deepseek")

    def _reasoning_replay_target(
        self,
        wire_model: str,
        provider_context: ProviderCallContext | None,
        *,
        preserve_reasoning: bool = False,
    ) -> ReplayTarget | None:
        """Route tag for reasoning replay: (state provider identity, wire model).

        The same pair is computed when capturing a response and when building
        the next request, so a payload replays only on the route and model that
        produced it. Plain-text reasoning routes (DeepSeek) never use it.
        """
        return replay_target_for(
            self._responses_state_provider(),
            wire_model,
            provider_context,
            enabled=self._reasoning_replay_available and not preserve_reasoning,
        )

    def _responses_wire_model(self, model_name: str) -> str:
        """The model name the Responses body carries, after configured overrides."""
        override = getattr(self, "_extra_body", {}).get("model")
        return override if isinstance(override, str) and override else model_name

    def reasoning_replay_target(self, model: str | None = None) -> ReplayTarget | None:
        """The tag capture and send use for ``model``, including an extra_body model override.

        This is the route tag only; it does not say whether the request will
        take the Responses transport.
        """
        return self._reasoning_replay_target(
            self._responses_wire_model(self._request_model_name(model or self.default_model)),
            None,
            preserve_reasoning=self._preserves_responses_reasoning(),
        )

    def can_resume_conversation_state(
        self,
        state: ProviderConversationState,
        model: str | None = None,
    ) -> bool:
        receipt = self.conversation_state_transport_receipt(model)
        return (
            receipt is not None
            and state.transport_receipt == receipt
            and responses_state_matches(
            state,
            provider=self._responses_state_provider(),
            model=self._responses_state_model(model),
            )
        )

    def accepts_native_compaction(
        self,
        compaction: NativeCompaction,
        model: str | None = None,
    ) -> bool:
        """True only for the Responses route and model that produced the item."""
        return compaction.matches(
            provider=self._responses_state_provider(),
            model=self._responses_wire_model(self._responses_state_model(model)),
        )

    def supports_bound_conversation_state(self) -> bool:
        """Return whether a fixed direct OpenAI Responses transport is in use."""
        return (
            self._bound_state_construction_eligible
            and self._spec is not None
            and self._spec.name == "openai"
            and self._api_type == "responses"
            and _normalized_direct_openai_responses_endpoint(self._effective_base)
            == self._bound_state_endpoint
            and self._default_headers == self._bound_state_wire_headers
            and self._extra_query == self._bound_state_wire_query
            and not getattr(self, "_extra_body", {})
        )

    def conversation_state_transport_receipt(
        self,
        model: str | None = None,
    ) -> ProviderConversationTransportReceipt | None:
        """Return the immutable direct Responses transport receipt, when eligible."""
        if not self.supports_bound_conversation_state():
            return None
        assert self._bound_state_credential is not None
        assert self._bound_state_endpoint is not None
        return ProviderConversationTransportReceipt(
            provider="openai",
            account=hashlib.sha256(self._bound_state_credential.encode("utf-8")).hexdigest(),
            endpoint=self._bound_state_endpoint,
            protocol="openai.responses.v1",
            model=self._responses_state_model(model),
        )

    def supports_native_compaction(self, model: str | None = None) -> bool:
        """Enable server compaction only on direct OpenAI Responses endpoints."""
        _ = model
        if (
            not self._native_compaction_available
            or self._api_type == "chat_completions"
        ):
            return False
        if self._spec is not None and self._spec.name != "openai":
            return False
        return _is_direct_openai_base(self._effective_base)

    def _responses_circuit_allows_probe(
        self,
        model: str | None,
        reasoning_effort: str | None,
    ) -> bool:
        """Return False when the Responses API circuit breaker is open."""
        key = _responses_circuit_key(model, self.default_model, reasoning_effort)
        failures = self._responses_failures.get(key, 0)
        if failures >= _RESPONSES_FAILURE_THRESHOLD:
            tripped = self._responses_tripped_at.get(key, 0.0)
            if (time.monotonic() - tripped) < _RESPONSES_PROBE_INTERVAL_S:
                return False
            # Half-open: allow one probe attempt
        return True

    def _record_responses_failure(self, model: str | None, reasoning_effort: str | None) -> None:
        key = _responses_circuit_key(model, self.default_model, reasoning_effort)
        count = self._responses_failures.get(key, 0) + 1
        self._responses_failures[key] = count
        if count >= _RESPONSES_FAILURE_THRESHOLD:
            self._responses_tripped_at[key] = time.monotonic()
            logger.warning(
                "Responses API circuit open for {} — falling back to Chat Completions",
                key,
            )

    def _record_responses_success(self, model: str | None, reasoning_effort: str | None) -> None:
        key = _responses_circuit_key(model, self.default_model, reasoning_effort)
        self._responses_failures.pop(key, None)
        self._responses_tripped_at.pop(key, None)

    @staticmethod
    def _should_fallback_from_responses_error(e: Exception) -> bool:
        """Fallback only for likely Responses API compatibility errors."""
        response = getattr(e, "response", None)
        status_code = getattr(e, "status_code", None)
        if status_code is None and response is not None:
            status_code = getattr(response, "status_code", None)
        if status_code not in {400, 404, 422}:
            return False

        body = (
            getattr(e, "body", None)
            or getattr(e, "doc", None)
            or getattr(response, "text", None)
        )
        body_text = str(body).lower() if body is not None else ""
        compatibility_markers = (
            "responses",
            "response api",
            "max_output_tokens",
            "instructions",
            "previous_response",
            "unsupported",
            "not supported",
            "unknown parameter",
            "unrecognized request argument",
        )
        return any(marker in body_text for marker in compatibility_markers)

    def _build_responses_body(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str | None,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str | None,
        tool_choice: str | dict[str, Any] | None,
        provider_context: ProviderCallContext | None = None,
    ) -> dict[str, Any]:
        """Build a Responses API body for direct OpenAI requests."""
        model_name = model or self.default_model
        model_name = self._request_model_name(model_name)
        sanitized_messages = self._sanitize_messages(
            self._sanitize_empty_content(messages),
            model_name,
            keep_reasoning_replay=True,
        )
        sanitized_state = (
            provider_context.conversation_state
            if provider_context is not None
            else None
        )
        if sanitized_state is not None:
            sanitized_state = sanitized_state.with_pending_messages(
                self._sanitize_messages(
                    self._sanitize_empty_content(sanitized_state.pending_messages),
                    model_name,
                    keep_reasoning_replay=True,
                )
            )
        is_deepseek = bool(self._spec and self._spec.name == "deepseek")
        preserve_reasoning = is_deepseek
        replay_target = self._reasoning_replay_target(
            self._responses_wire_model(model_name),
            provider_context,
            preserve_reasoning=preserve_reasoning,
        )
        canonical_summary = (
            provider_context is not None
            and provider_context.source_summary_mode == "canonical"
        )
        instructions, input_items, replayed = prepare_responses_input(
            sanitized_messages,
            state=sanitized_state,
            provider=self._responses_state_provider(),
            model=model_name,
            preserve_reasoning=preserve_reasoning,
            replay_reasoning=replay_target is not None,
            replay_model=replay_target.model if replay_target is not None else None,
        )
        native_compaction = (
            provider_context.native_compaction if provider_context is not None else None
        )
        if native_compaction is not None:
            # The item stands in for the history, so a request that cannot send it
            # must fail rather than go out with the history missing.
            if not native_compaction.matches(
                provider=self._responses_state_provider(),
                model=self._responses_wire_model(model_name),
            ):
                raise ProviderRequestRejected(reason="native_compaction_route_mismatch")
            input_items = [*native_compaction.input_items(), *input_items]
            replayed = True

        body: dict[str, Any] = {
            "model": model_name,
            "instructions": instructions or None,
            "input": input_items,
            "store": False,
            "stream": False,
        }
        output_cap = self._optional_output_cap(max_tokens, provider_context)
        if output_cap is not None:
            body["max_output_tokens"] = output_cap
        compact_threshold = resolve_compact_threshold(
            (
                provider_context.context_window_tokens
                if provider_context is not None
                else None
            ),
            max_tokens,
        )
        if self.supports_native_compaction(model_name) and compact_threshold is not None:
            body["context_management"] = [{
                "type": "compaction",
                "compact_threshold": compact_threshold,
            }]

        if self._supports_temperature(model_name, reasoning_effort):
            body["temperature"] = temperature

        # The capability follows the model the server sees, so an alias routed
        # through an extra_body model override is judged by its wire name too.
        replay_capable = supports_all_turns_reasoning_context(
            model_name
        ) or supports_all_turns_reasoning_context(self._responses_wire_model(model_name))
        if not preserve_reasoning and (
            not self._supports_temperature(model_name, reasoning_effort) or replay_capable
        ):
            body["include"] = [ENCRYPTED_REASONING_INCLUDE]
        if reasoning_effort and (reasoning_effort.lower() != "none" or is_deepseek):
            body["reasoning"] = {"effort": reasoning_effort}
        if (
            (replayed or input_has_replayed_reasoning(input_items))
            and self._reasoning_context_available
            and replay_capable
        ):
            body.setdefault("reasoning", {})["context"] = ALL_TURNS_REASONING_CONTEXT

        if tools:
            body["tools"] = convert_tools(tools)
            body["tool_choice"] = tool_choice or "auto"
            if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
                function_choice = self._maybe_mapping(tool_choice.get("function"))
                if function_choice is not None:
                    # Generic Chat choices need the Responses flat function shape.
                    body["tool_choice"] = {"type": "function", "name": function_choice.get("name")}
        elif tool_choice == "none":
            body["tool_choice"] = "none"

        extra_body = getattr(self, "_extra_body", {})
        default_tools = (
            getattr(self._spec, "responses_default_tools", ())
            if self._spec is not None
            else ()
        )
        extra_tools = extra_body.get("tools")
        configured_hosted_tools = bool(default_tools) or (
            isinstance(extra_tools, list)
            and any(
                _is_hosted_web_search_tool(tool)
                or not isinstance(tool, dict)
                or cast(dict[str, Any], tool).get("type") != "function"
                for tool in cast(list[object], extra_tools)
            )
        )
        if canonical_summary and (
            configured_hosted_tools or self._hosted_web_search_enabled()
        ):
            raise ProviderRequestRejected(reason="unsupported_auxiliary_envelope")
        if "tools" not in extra_body and default_tools:
            body["tools"] = [
                *cast(list[object], body.get("tools", [])),
                *({"type": tool_type} for tool_type in default_tools),
            ]
        if extra_body:
            body = _merge_responses_extra_body(body, extra_body)

        if canonical_summary:
            body.pop("tools", None)
            body.pop("tool_choice", None)
        elif self._hosted_web_search_enabled():
            configured_tools = body.get("tools")
            if isinstance(configured_tools, list):
                managed_tools: list[object] = []
                hosted_search_seen = False
                for tool in cast(list[object], configured_tools):
                    if _is_named_function_tool(tool, "web_search"):
                        continue
                    if _is_hosted_web_search_tool(tool):
                        if hosted_search_seen:
                            continue
                        hosted_search_seen = True
                    managed_tools.append(tool)
                body["tools"] = managed_tools
            if self._spec and self._spec.name == "openai":
                source_include = "web_search_call.action.sources"
                configured_include = body.get("include")
                if isinstance(configured_include, list):
                    if source_include not in configured_include:
                        body["include"] = [*configured_include, source_include]
                else:
                    body["include"] = [source_include]

        session_id = provider_context.session_id if provider_context is not None else None
        if self.supports_prompt_cache_key and session_id:
            body["prompt_cache_key"] = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
        return body

    async def _create_response_with_compaction_fallback(
        self,
        client: Any,
        body: dict[str, Any],
        provider_context: ProviderCallContext | None = None,
        *,
        completion_reserve_tokens: int | None = None,
    ) -> Any:
        """Retry Responses once per unsupported optional feature.

        Tolerated compatibility errors: server compaction, the
        ``reasoning.context`` field, and replayed encrypted reasoning that the
        route cannot decrypt (pooled keys/orgs, proxies). Each is dropped from
        the body and disabled for this provider instance, then the request is
        resent without it.
        """
        retried: set[str] = set()
        while True:
            try:
                self.validate_finalized_request(
                    body, transport="openai_responses", model=str(body.get("model") or ""),
                    provider_context=provider_context,
                    completion_reserve_tokens=completion_reserve_tokens,
                )
                self._record_transport_attempt(provider_context)
                return await client.responses.create(**body)
            except Exception as exc:
                if provider_context is not None and provider_context.single_attempt:
                    raise
                if (
                    "compaction" not in retried
                    and "context_management" in body
                    and is_compaction_compatibility_error(exc)
                ):
                    retried.add("compaction")
                    self._native_compaction_available = False
                    body.pop("context_management", None)
                    logger.warning(
                        "Responses server compaction unsupported; disabled for this "
                        "provider instance (status={})",
                        getattr(exc, "status_code", None),
                    )
                    continue
                feature = apply_replay_fallback(body, exc, retried)
                if feature is None:
                    raise
                retried.add(feature)
                if feature == FALLBACK_REASONING_CONTEXT:
                    self._reasoning_context_available = False
                else:
                    self._reasoning_replay_available = False
                logger.warning(
                    "Responses route rejected {}; disabled for this provider instance "
                    "(status={})",
                    feature,
                    getattr(exc, "status_code", None),
                )

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _maybe_mapping(value: object) -> dict[str, Any] | None:
        if isinstance(value, dict):
            return cast(dict[str, Any], value)
        model_dump = getattr(value, "model_dump", None)
        if callable(model_dump):
            dumped: object = model_dump()
            if isinstance(dumped, dict):
                return cast(dict[str, Any], dumped)
        return None

    @classmethod
    def _extract_text_content(cls, value: object) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts: list[str] = []
            for item in cast(list[object], value):
                item_map = cls._maybe_mapping(item)
                if item_map:
                    # Skip Mistral-style {"type":"thinking","thinking":[...]}
                    # blocks: their text belongs in reasoning_content.
                    if item_map.get("type") == "thinking":
                        continue
                    text = item_map.get("text")
                    if isinstance(text, str):
                        parts.append(text)
                        continue
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    parts.append(text)
                    continue
                if isinstance(item, str):
                    parts.append(item)
            return "".join(parts) or None
        return str(value)

    @classmethod
    def _extract_thinking_content(cls, value: object) -> str | None:
        """Extract reasoning text from Mistral-style thinking blocks.

        Mistral returns content as a list mixing
        ``{"type":"thinking","thinking":[{"type":"text","text":...}]}`` and
        ``{"type":"text","text":...}``. The thinking text belongs in
        ``reasoning_content`` so the agent can surface it as a reasoning
        trace rather than as the assistant's reply.
        """
        if not isinstance(value, list):
            return None
        parts: list[str] = []
        for item in cast(list[object], value):
            item_map = cls._maybe_mapping(item)
            if not item_map:
                continue
            if item_map.get("type") != "thinking":
                continue
            inner = item_map.get("thinking")
            text = cls._extract_text_content(inner)
            if text:
                parts.append(text)
        return "".join(parts) or None

    @classmethod
    def _extract_usage(cls, response: Any) -> LLMUsage | None:
        """Extract token usage from an OpenAI-compatible response.

        Handles both dict-based (raw JSON) and object-based (SDK Pydantic)
        responses. Provider-specific cache fields are normalized once at
        this Chat Completions wire boundary.
        """
        # --- resolve usage object ---
        usage_obj = None
        response_map = cls._maybe_mapping(response)
        if response_map is not None:
            usage_obj = response_map.get("usage")
        elif hasattr(response, "usage") and response.usage:
            usage_obj = response.usage

        usage_map = cls._maybe_mapping(usage_obj)
        if usage_map is not None:
            input_tokens = int(usage_map.get("prompt_tokens") or 0)
            output_tokens = int(usage_map.get("completion_tokens") or 0)
        elif usage_obj:
            input_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
            output_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        else:
            return None

        wire_total = cls._get_nested_int(usage_obj, ("total_tokens",))

        cache_read: int | None = None
        # --- cached_tokens (normalised across Chat-compatible providers) ---
        # Try nested paths first (dict), fall back to attribute (SDK object).
        # Priority order ensures the most specific field wins.
        for path in (
            ("prompt_tokens_details", "cached_tokens"),  # OpenAI/Zhipu/MiniMax/Qwen/Mistral/xAI
            ("cached_tokens",),                          # StepFun/Moonshot (top-level)
            ("prompt_cache_hit_tokens",),                # DeepSeek/SiliconFlow
        ):
            cached = cls._get_nested_int(usage_map, path)
            if cached is None and usage_obj:
                cached = cls._get_nested_int(usage_obj, path)
            if cached is not None:
                cache_read = cached
                break

        cache_write = cls._get_nested_int(
            usage_obj,
            ("prompt_tokens_details", "cache_write_tokens"),
        )
        reasoning = cls._get_nested_int(
            usage_obj,
            ("completion_tokens_details", "reasoning_tokens"),
        )

        return LLMUsage.reported(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=wire_total,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            reasoning_tokens=reasoning,
        )

    @staticmethod
    def _get_nested_int(obj: object, path: tuple[str, ...]) -> int | None:
        """Return a present usage count while preserving explicit zero.

        Supports both dict-key access and attribute access so it works
        uniformly with raw JSON dicts **and** SDK Pydantic models.
        """
        current: object = obj
        for segment in path:
            if current is None:
                return None
            if isinstance(current, dict):
                current = cast(dict[str, Any], current).get(segment)
            else:
                current = getattr(current, segment, None)
        if current is None or isinstance(current, bool):
            return None
        try:
            return int(cast(Any, current))
        except (TypeError, ValueError):
            return None

    def _parse(self, response: Any) -> LLMResponse:
        if isinstance(response, str):
            return _reject_unparsed_tool_output(LLMResponse(content=response, finish_reason="stop"))

        response_map = self._maybe_mapping(response)
        if response_map is not None:
            choices = cast(
                list[object],
                response_map.get("choices") or [],
            )
            if not choices:
                content = self._extract_text_content(
                    response_map.get("content") or response_map.get("output_text")
                )
                reasoning_content = self._extract_text_content(
                    response_map.get("reasoning_content")
                )
                if content is not None:
                    return _reject_unparsed_tool_output(LLMResponse(
                        content=content,
                        reasoning_content=reasoning_content,
                        finish_reason=str(response_map.get("finish_reason") or "stop"),
                        usage=self._extract_usage(response_map),
                    ))
                return LLMResponse(
                    content="Error: API returned empty choices.",
                    finish_reason="error",
                    error_kind="empty",
                )

            choice0 = self._maybe_mapping(choices[0]) or {}
            msg0 = self._maybe_mapping(choice0.get("message")) or {}
            content = self._extract_text_content(msg0.get("content"))
            finish_reason = str(choice0.get("finish_reason") or "stop")

            raw_tool_calls: list[object] = []
            # StepFun: fallback to reasoning field when content is empty
            if not content and msg0.get("reasoning") and self._spec and self._spec.reasoning_as_content:
                content = self._extract_text_content(msg0.get("reasoning"))
            reasoning_content = msg0.get("reasoning_content")
            if reasoning_content is None and msg0.get("reasoning"):
                reasoning_content = self._extract_text_content(msg0.get("reasoning"))
            # Mistral reasoning models return thinking text inside the content
            # array; lift it into reasoning_content so the runner records it
            # under the reasoning trace.
            spec = getattr(self, "_spec", None)
            if reasoning_content is None and getattr(spec, "extract_thinking_blocks", False):
                reasoning_content = self._extract_thinking_content(msg0.get("content"))
            for ch in choices:
                ch_map = self._maybe_mapping(ch) or {}
                m = self._maybe_mapping(ch_map.get("message")) or {}
                message_tool_calls = cast(object, m.get("tool_calls"))
                if isinstance(message_tool_calls, list) and message_tool_calls:
                    raw_tool_calls.extend(
                        cast(list[object], message_tool_calls)
                    )
                    if ch_map.get("finish_reason") in ("tool_calls", "stop"):
                        finish_reason = str(ch_map["finish_reason"])
                if not content:
                    content = self._extract_text_content(m.get("content"))
                if reasoning_content is None:
                    reasoning_content = m.get("reasoning_content")

            # Deduplicate tool call IDs (same pattern as streaming path)
            # Some providers reuse the same ID for parallel tool calls.
            _seen_tc_ids: set[str] = set()
            parsed_tool_calls: list[ToolCallRequest] = []
            for tc in raw_tool_calls:
                tc_map = self._maybe_mapping(tc) or {}
                fn = self._maybe_mapping(tc_map.get("function")) or {}
                args = parse_tool_arguments(fn.get("arguments", {}))
                ec, prov, fn_prov = _extract_tc_extras(tc)
                raw_id = str(tc_map.get("id") or _short_tool_id())
                if not raw_id or raw_id in _seen_tc_ids:
                    raw_id = _short_tool_id()
                _seen_tc_ids.add(raw_id)
                parsed_tool_calls.append(ToolCallRequest(
                    id=raw_id,
                    name=str(fn.get("name") or ""),
                    arguments=args,
                    extra_content=ec,
                    provider_specific_fields=prov,
                    function_provider_specific_fields=fn_prov,
                ))
            if not parsed_tool_calls:
                content, parsed_tool_calls = _extract_text_tool_calls(content)

            return _reject_unparsed_tool_output(LLMResponse(
                content=content,
                tool_calls=parsed_tool_calls,
                finish_reason=finish_reason,
                usage=self._extract_usage(response_map),
                reasoning_content=reasoning_content if isinstance(reasoning_content, str) else None,
            ))

        if not response.choices:
            return LLMResponse(
                content="Error: API returned empty choices.",
                finish_reason="error",
                error_kind="empty",
            )

        choice = response.choices[0]
        msg = choice.message
        content = msg.content
        finish_reason = choice.finish_reason

        raw_sdk_tool_calls: list[Any] = []
        for ch in response.choices:
            m = ch.message
            if hasattr(m, "tool_calls") and m.tool_calls:
                raw_sdk_tool_calls.extend(m.tool_calls)
                if ch.finish_reason in ("tool_calls", "stop"):
                    finish_reason = ch.finish_reason
            if not content and m.content:
                content = m.content
            if not content and getattr(m, "reasoning", None) and self._spec and self._spec.reasoning_as_content:
                content = m.reasoning

        tool_calls: list[ToolCallRequest] = []
        for tc in raw_sdk_tool_calls:
            args = parse_tool_arguments(tc.function.arguments)
            ec, prov, fn_prov = _extract_tc_extras(tc)
            tool_calls.append(ToolCallRequest(
                id=str(getattr(tc, "id", None) or _short_tool_id()),
                name=tc.function.name,
                arguments=args,
                extra_content=ec,
                provider_specific_fields=prov,
                function_provider_specific_fields=fn_prov,
            ))
        if not tool_calls:
            content, tool_calls = _extract_text_tool_calls(content)

        reasoning_content = getattr(msg, "reasoning_content", None)
        if reasoning_content is None and getattr(msg, "reasoning", None):
            reasoning_content = msg.reasoning

        return _reject_unparsed_tool_output(LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason or "stop",
            usage=self._extract_usage(response),
            reasoning_content=reasoning_content,
        ))

    @classmethod
    def _parse_chunks(cls, chunks: list[Any]) -> LLMResponse:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tc_bufs: dict[int, dict[str, Any]] = {}
        finish_reason = "stop"
        usage: LLMUsage | None = None

        def _accum_tc(tc: Any, idx_hint: int) -> None:
            """Accumulate one streaming tool-call delta into *tc_bufs*."""
            tc_index: int = _get(tc, "index") if _get(tc, "index") is not None else idx_hint
            buf = tc_bufs.setdefault(tc_index, {
                "id": "", "name": "", "arguments": "",
                "extra_content": None, "prov": None, "fn_prov": None,
            })
            tc_id = _get(tc, "id")
            if tc_id:
                buf["id"] = str(tc_id)
            fn = _get(tc, "function")
            if fn is not None:
                fn_name = _get(fn, "name")
                if fn_name:
                    buf["name"] = str(fn_name)
                fn_args = _get(fn, "arguments")
                if fn_args:
                    buf["arguments"] += str(fn_args)
            ec, prov, fn_prov = _extract_tc_extras(tc)
            if ec:
                buf["extra_content"] = ec
            if prov:
                buf["prov"] = prov
            if fn_prov:
                buf["fn_prov"] = fn_prov

        def _accum_legacy_function_call(function_call: Any) -> None:
            """Accumulate legacy ``delta.function_call`` streaming chunks."""
            if not function_call:
                return
            buf = tc_bufs.setdefault(0, {
                "id": "", "name": "", "arguments": "",
                "extra_content": None, "prov": None, "fn_prov": None,
            })
            fn_name = _get(function_call, "name")
            if fn_name:
                buf["name"] = str(fn_name)
            fn_args = _get(function_call, "arguments")
            if fn_args:
                buf["arguments"] += str(fn_args)

        for chunk in chunks:
            if isinstance(chunk, str):
                content_parts.append(chunk)
                continue

            chunk_map = cls._maybe_mapping(chunk)
            if chunk_map is not None:
                choices = cast(
                    list[object],
                    chunk_map.get("choices") or [],
                )
                if not choices:
                    usage = cls._extract_usage(chunk_map) or usage
                    text = cls._extract_text_content(
                        chunk_map.get("content") or chunk_map.get("output_text")
                    )
                    if text:
                        content_parts.append(text)
                    continue
                choice = cls._maybe_mapping(choices[0]) or {}
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
                delta = cls._maybe_mapping(choice.get("delta")) or {}
                raw_delta_content = delta.get("content")
                text = cls._extract_text_content(raw_delta_content)
                if text:
                    content_parts.append(text)
                text = cls._extract_text_content(delta.get("reasoning_content"))
                if not text:
                    text = cls._extract_text_content(delta.get("reasoning"))
                if not text:
                    # Mistral streams thinking inside the content array as
                    # {"type":"thinking", thinking:[{"type":"text", ...}]}.
                    text = cls._extract_thinking_content(raw_delta_content)
                if text:
                    reasoning_parts.append(text)
                for idx, tc in enumerate(
                    cast(
                        Iterable[object],
                        delta.get("tool_calls") or [],
                    )
                ):
                    _accum_tc(tc, idx)
                _accum_legacy_function_call(delta.get("function_call"))
                usage = cls._extract_usage(chunk_map) or usage
                continue

            if not chunk.choices:
                usage = cls._extract_usage(chunk) or usage
                continue
            choice = chunk.choices[0]
            if choice.finish_reason:
                finish_reason = choice.finish_reason
            delta = choice.delta
            if delta and delta.content:
                text = cls._extract_text_content(delta.content)
                if text:
                    content_parts.append(text)
                thinking_text = cls._extract_thinking_content(delta.content)
                if thinking_text:
                    reasoning_parts.append(thinking_text)
            if delta:
                reasoning = getattr(delta, "reasoning_content", None)
                if not reasoning:
                    reasoning = getattr(delta, "reasoning", None)
                if reasoning:
                    text = cls._extract_text_content(reasoning)
                    if text:
                        reasoning_parts.append(text)
            delta_tool_calls = (
                cast(Iterable[object], getattr(delta, "tool_calls", None) or [])
                if delta
                else ()
            )
            for tc in delta_tool_calls:
                _accum_tc(tc, getattr(tc, "index", 0))
            if delta:
                _accum_legacy_function_call(getattr(delta, "function_call", None))

        # Some providers (e.g. Zhipu/GLM) reuse the same tool_call id for
        # parallel tool calls in streaming mode. Deduplicate before building
        # the response so downstream tool messages don't collide.
        _seen_tc_ids: set[str] = set()
        for b in tc_bufs.values():
            if not b["id"] or b["id"] in _seen_tc_ids:
                b["id"] = _short_tool_id()
            _seen_tc_ids.add(b["id"])

        content = "".join(content_parts) or None
        tool_calls = [
            ToolCallRequest(
                id=b["id"] or _short_tool_id(),
                name=b["name"],
                arguments=parse_tool_arguments(b["arguments"]),
                extra_content=b.get("extra_content"),
                provider_specific_fields=b.get("prov"),
                function_provider_specific_fields=b.get("fn_prov"),
            )
            for b in tc_bufs.values()
        ]
        if not tool_calls:
            content, tool_calls = _extract_text_tool_calls(content)

        return _reject_unparsed_tool_output(LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            reasoning_content="".join(reasoning_parts) or None,
        ))

    @classmethod
    def _extract_error_metadata(cls, e: Exception) -> dict[str, Any]:
        response = getattr(e, "response", None)
        headers = getattr(response, "headers", None)
        payload = (
            getattr(e, "body", None)
            or getattr(e, "doc", None)
            or getattr(response, "text", None)
        )
        if payload is None and response is not None:
            response_json = getattr(response, "json", None)
            if callable(response_json):
                try:
                    payload = response_json()
                except Exception:
                    payload = None
        error_type, error_code = LLMProvider._extract_error_type_code(payload)

        status_code = getattr(e, "status_code", None)
        if status_code is None and response is not None:
            status_code = getattr(response, "status_code", None)

        should_retry: bool | None = None
        if headers is not None:
            raw = headers.get("x-should-retry")
            if isinstance(raw, str):
                lowered = raw.strip().lower()
                if lowered == "true":
                    should_retry = True
                elif lowered == "false":
                    should_retry = False

        error_kind: str | None = None
        error_name = e.__class__.__name__.lower()
        if "timeout" in error_name:
            error_kind = "timeout"
        elif "connection" in error_name:
            error_kind = "connection"

        return {
            "error_status_code": int(status_code) if status_code is not None else None,
            "error_kind": error_kind,
            "error_type": error_type,
            "error_code": error_code,
            "error_retry_after_s": cls._extract_retry_after_from_headers(headers),
            "error_should_retry": should_retry,
        }

    @staticmethod
    def _handle_error(
        e: Exception,
        *,
        spec: ProviderSpec | None = None,
        api_base: str | None = None,
    ) -> LLMResponse:
        body = (
            getattr(e, "doc", None)
            or getattr(e, "body", None)
            or getattr(getattr(e, "response", None), "text", None)
        )
        body_text = body if isinstance(body, str) else str(body) if body is not None else ""
        msg = f"Error: {body_text.strip()[:500]}" if body_text.strip() else f"Error calling LLM: {e}"

        text = f"{body_text} {e}".lower()
        if spec and spec.is_local and ("502" in text or "connection" in text or "refused" in text):
            msg += (
                "\nHint: this is a local model endpoint. Check that the local server is reachable at "
                f"{api_base or spec.default_api_base}, and if you are using a proxy/tunnel, make sure it "
                "can reach your local Ollama/vLLM service instead of routing localhost through the remote host."
            )

        response = getattr(e, "response", None)
        retry_after = LLMProvider._extract_retry_after_from_headers(getattr(response, "headers", None))
        if retry_after is None:
            retry_after = LLMProvider._extract_retry_after(msg)
        return LLMResponse(
            content=msg,
            finish_reason="error",
            retry_after=retry_after,
            **OpenAICompatProvider._extract_error_metadata(e),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def chat_with_context(
        self,
        *,
        provider_context: ProviderCallContext,
        **kwargs: Any,
    ) -> LLMResponse:
        return await self.chat(
            **kwargs,
            provider_context=provider_context,
        )

    async def chat_stream_with_context(
        self,
        *,
        provider_context: ProviderCallContext,
        **kwargs: Any,
    ) -> LLMResponse:
        return await self.chat_stream(
            **kwargs,
            provider_context=provider_context,
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        provider_context: ProviderCallContext | None = None,
    ) -> LLMResponse:
        messages, provider_context = self._prepare_local_tool_image_batch(
            messages,
            provider_context,
        )
        client = await self._ensure_client()
        try:
            if self._should_use_responses_api(model, reasoning_effort):
                try:
                    body = self._build_responses_body(
                        messages, tools, model, max_tokens, temperature,
                        reasoning_effort, tool_choice,
                        provider_context,
                    )
                    responses_raw = await self._create_response_with_compaction_fallback(
                        client,
                        body,
                        provider_context,
                        completion_reserve_tokens=max_tokens,
                    )
                    result = parse_response_output(
                        responses_raw,
                        state_provider=self._responses_state_provider(),
                        state_model=str(body["model"]),
                        state_input_items=cast(list[dict[str, Any]], body["input"]),
                        transport_receipt=self.conversation_state_transport_receipt(
                            str(body["model"])
                        ),
                        replay_target=self._reasoning_replay_target(
                            str(body["model"]),
                            provider_context,
                            preserve_reasoning=self._preserves_responses_reasoning(),
                        ),
                    )
                    self._record_responses_success(model, reasoning_effort)
                    return result
                except ProviderRequestRejected:
                    raise
                except Exception as responses_error:
                    if provider_context is not None and provider_context.single_attempt:
                        raise
                    if self._spec and self._spec.name == "github_copilot":
                        # Copilot gateway exposes GPT-5/o-series only via /responses;
                        # falling back to /chat/completions cannot succeed and would
                        # hide the real error.
                        raise
                    if self._responses_is_required():
                        raise
                    if not self._should_fallback_from_responses_error(responses_error):
                        raise
                    self._record_responses_failure(model, reasoning_effort)

            kwargs, body = self._prepare_chat_request(
                messages,
                tools,
                model,
                max_tokens,
                temperature,
                reasoning_effort,
                tool_choice,
                stream=False,
                provider_context=provider_context,
            )
            self.validate_finalized_request(
                body,
                transport="openai_chat_completions",
                model=str(body.get("model") or ""),
                provider_context=provider_context,
                completion_reserve_tokens=max_tokens,
                policy=self._request_budget_policy,
            )
            self._record_transport_attempt(provider_context)
            chat_raw = cast(
                Any,
                await client.chat.completions.create(**kwargs),
            )
            result = self._parse(chat_raw)
            if result.finish_reason != "error":
                result.local_usage_receipt = self._make_local_usage_receipt(
                    body,
                    provider_context,
                )
            return result
        except ProviderRequestRejected:
            raise
        except Exception as e:
            overflow = self._backend_context_overflow(e)
            if overflow is not None:
                raise overflow from e
            return self._handle_error(e, spec=self._spec, api_base=self.api_base)

    async def _chat_stream_responses(
        self,
        client: Any,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str | None,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str | None,
        tool_choice: str | dict[str, Any] | None,
        provider_context: ProviderCallContext | None,
        idle_timeout_s: float,
        timeout_reason: list[str],
        callbacks: dict[str, Callable[..., Awaitable[None]] | None],
    ) -> LLMResponse:
        """Stream one Responses request and close its actual SDK objects."""
        responses_stream: object | None = None
        responses_iter: AsyncIterator[Any] | None = None
        timed_iterator: AsyncIterator[Any] | None = None
        preserve_cleanup_outcome = False
        try:
            has_foreground_timeout = provider_context is not None and (
                provider_context.stream_idle_timeout_seconds is not None
                or provider_context.request_deadline_monotonic is not None
            )
            first_sdk_chunk_deadline: float | None = (
                time.monotonic() + idle_timeout_s if has_foreground_timeout else None
            )
            responses_client = client
            body = self._build_responses_body(
                messages,
                tools,
                model,
                max_tokens,
                temperature,
                reasoning_effort,
                tool_choice,
                provider_context,
            )
            body["stream"] = True
            if has_foreground_timeout:
                request_timeout, timeout_reason[0] = self._stream_timeout_budget(
                    provider_context,
                    idle_timeout_s,
                    idle_deadline_monotonic=first_sdk_chunk_deadline,
                )
                if request_timeout <= 0:
                    raise asyncio.TimeoutError
                with_options = getattr(client, "with_options", None)
                if callable(with_options):
                    responses_client = with_options(timeout=request_timeout)
                create_stream = self._create_response_with_compaction_fallback(
                    responses_client,
                    body,
                    provider_context,
                    completion_reserve_tokens=max_tokens,
                )
                responses_stream = await asyncio.wait_for(
                    create_stream,
                    timeout=request_timeout,
                )
            else:
                responses_stream = await self._create_response_with_compaction_fallback(
                    responses_client,
                    body,
                    provider_context,
                    completion_reserve_tokens=max_tokens,
                )

            iterator_factory = getattr(responses_stream, "__aiter__", None)
            if not callable(iterator_factory):
                raise TypeError("SDK Responses stream is not asynchronously iterable")
            responses_iterator: object = iterator_factory()
            if not callable(getattr(responses_iterator, "__anext__", None)):
                raise TypeError("SDK Responses stream iterator has no async next method")
            responses_iter = cast(AsyncIterator[Any], responses_iterator)

            async def _timed_stream() -> AsyncIterator[Any]:
                nonlocal first_sdk_chunk_deadline
                while True:
                    try:
                        wait_timeout = idle_timeout_s
                        if has_foreground_timeout:
                            wait_timeout, timeout_reason[0] = self._stream_timeout_budget(
                                provider_context,
                                idle_timeout_s,
                                idle_deadline_monotonic=first_sdk_chunk_deadline,
                            )
                        yield await asyncio.wait_for(
                            responses_iter.__anext__(),
                            timeout=wait_timeout,
                        )
                    except StopAsyncIteration:
                        break
                    first_sdk_chunk_deadline = time.monotonic() + idle_timeout_s

            timed_iterator = _timed_stream()
            capture = ResponsesStreamCapture()
            try:
                content, tool_calls, finish_reason, usage, reasoning_content = (
                    await consume_sdk_stream(
                        timed_iterator,
                        callbacks["on_content_delta"],
                        on_tool_call_delta=callbacks["on_tool_call_delta"],
                        on_reasoning_delta=callbacks["on_thinking_delta"],
                        capture=capture,
                    )
                )
            except RuntimeError as exc:
                if (
                    str(exc) == MISSING_TERMINAL_EVENT_MESSAGE
                    and provider_context is not None
                    and provider_context.source_summary_mode is not None
                ):
                    # A summary request may use its visible partial text, but
                    # only as an explicitly incomplete auxiliary result.
                    return LLMResponse(
                        content=f"Error calling LLM: {exc}",
                        finish_reason="error",
                        error_kind="summary_incomplete_stream",
                        error_should_retry=False,
                    )
                raise
            incomplete_auxiliary = (
                provider_context is not None
                and provider_context.source_summary_mode is not None
                and not capture.succeeded
            )
            if incomplete_auxiliary:
                finish_reason = "error"
            self._record_responses_success(model, reasoning_effort)
            result = LLMResponse(
                content=content or None,
                tool_calls=tool_calls,
                finish_reason=finish_reason,
                usage=usage,
                reasoning_content=reasoning_content,
                error_kind="summary_incomplete_stream" if incomplete_auxiliary else None,
            )
            if capture.completed:
                result.reasoning_replay = capture_reasoning_replay(
                    capture.output_items,
                    target=self._reasoning_replay_target(
                        str(body["model"]),
                        provider_context,
                        preserve_reasoning=self._preserves_responses_reasoning(),
                    ),
                    finish_reason=finish_reason,
                    completed=capture.succeeded,
                )
            if capture.completed and is_replayable_finish_reason(finish_reason):
                transport_receipt = self.conversation_state_transport_receipt(
                    str(body["model"])
                )
                result.provider_state = build_responses_state(
                    provider=self._responses_state_provider(),
                    model=str(body["model"]),
                    input_items=cast(list[dict[str, Any]], body["input"]),
                    output_items=capture.output_items,
                    usage=usage,
                    transport_receipt=transport_receipt,
                )
                result.native_compaction = extract_native_compaction(
                    capture.output_items,
                    provider=self._responses_state_provider(),
                    model=str(body["model"]),
                )
            return result
        except asyncio.CancelledError:
            preserve_cleanup_outcome = True
            raise
        except ProviderRequestRejected:
            preserve_cleanup_outcome = True
            raise
        except BaseException:
            preserve_cleanup_outcome = True
            raise
        finally:
            await self._close_sdk_stream(
                timed_iterator,
                responses_stream,
                additional_iterators=(responses_iter,) if responses_iter is not None else (),
                preserve_active_error=preserve_cleanup_outcome,
                deadline_monotonic=(
                    provider_context.request_deadline_monotonic
                    if provider_context is not None
                    else None
                ),
            )

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        on_content_delta: Callable[[str], Awaitable[None]] | None = None,
        on_thinking_delta: Callable[[str], Awaitable[None]] | None = None,
        on_tool_call_delta: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        provider_context: ProviderCallContext | None = None,
    ) -> LLMResponse:
        messages, provider_context = self._prepare_local_tool_image_batch(
            messages,
            provider_context,
        )
        chat_stream: object | None = None
        stream_iter: AsyncIterator[Any] | None = None
        preserve_cleanup_outcome = False
        delivered = [False]
        callbacks: dict[str, Callable[..., Awaitable[None]] | None] = {
            "on_content_delta": on_content_delta,
            "on_thinking_delta": on_thinking_delta,
            "on_tool_call_delta": on_tool_call_delta,
        }
        track_stream_delivery(callbacks, delivered)
        on_content_delta = callbacks["on_content_delta"]
        on_thinking_delta = callbacks["on_thinking_delta"]
        on_tool_call_delta = callbacks["on_tool_call_delta"]
        client = await self._ensure_client()
        idle_timeout_s = (
            self._configured_timeout
            if self._configured_timeout is not None
            else resolve_stream_idle_timeout_s()
        )
        if (
            provider_context is not None
            and provider_context.stream_idle_timeout_seconds is not None
        ):
            idle_timeout_s = provider_context.stream_idle_timeout_seconds
        timeout_reason = ["summary_idle_timeout"]
        try:
            if self._should_use_responses_api(model, reasoning_effort):
                try:
                    return await self._chat_stream_responses(
                        client,
                        messages,
                        tools,
                        model,
                        max_tokens,
                        temperature,
                        reasoning_effort,
                        tool_choice,
                        provider_context,
                        idle_timeout_s,
                        timeout_reason,
                        callbacks,
                    )
                except ProviderRequestRejected:
                    raise
                except Exception as responses_error:
                    if delivered[0]:
                        raise
                    if provider_context is not None and provider_context.single_attempt:
                        raise
                    if self._spec and self._spec.name == "github_copilot":
                        # Copilot gateway exposes GPT-5/o-series only via /responses;
                        # falling back to /chat/completions cannot succeed and would
                        # hide the real error.
                        raise
                    if self._responses_is_required():
                        raise
                    if not self._should_fallback_from_responses_error(responses_error):
                        raise
                    self._record_responses_failure(model, reasoning_effort)

            request_timeout, timeout_reason[0] = self._stream_timeout_budget(
                provider_context,
                idle_timeout_s,
            )
            has_foreground_timeout = provider_context is not None and (
                provider_context.stream_idle_timeout_seconds is not None
                or provider_context.request_deadline_monotonic is not None
            )
            kwargs, body = self._prepare_chat_request(
                messages,
                tools,
                model,
                max_tokens,
                temperature,
                reasoning_effort,
                tool_choice,
                stream=True,
                provider_context=provider_context,
                timeout=request_timeout if has_foreground_timeout else None,
            )
            self.validate_finalized_request(
                body,
                transport="openai_chat_completions_stream",
                model=str(body.get("model") or ""),
                provider_context=provider_context,
                completion_reserve_tokens=max_tokens,
                policy=self._request_budget_policy,
            )
            request_timeout, timeout_reason[0] = self._stream_timeout_budget(
                provider_context,
                idle_timeout_s,
            )
            if has_foreground_timeout and request_timeout <= 0:
                raise asyncio.TimeoutError
            if has_foreground_timeout:
                kwargs["timeout"] = request_timeout
            first_sdk_chunk_deadline: float | None = (
                time.monotonic() + idle_timeout_s
            )
            self._record_transport_attempt(provider_context)
            create_result: object = cast(
                object,
                client.chat.completions.create(**kwargs),
            )
            if not inspect.isawaitable(create_result):
                raise TypeError("SDK stream creation did not return an awaitable")
            create_call = cast(Awaitable[object], create_result)
            if has_foreground_timeout:
                chat_stream = await asyncio.wait_for(create_call, timeout=request_timeout)
            else:
                chat_stream = await create_call
            chunks: list[Any] = []
            observed_terminal_chunk = False
            # Withhold only a leading protocol envelope (including split tags).
            # Ordinary answers resume streaming as soon as the prefix differs.
            content_prefix = ""
            content_is_text = False
            iterator_factory = getattr(chat_stream, "__aiter__", None)
            if not callable(iterator_factory):
                raise TypeError("SDK stream response is not asynchronously iterable")
            iterator: object = iterator_factory()
            if not callable(getattr(iterator, "__anext__", None)):
                raise TypeError("SDK stream iterator has no async next method")
            stream_iter = cast(AsyncIterator[Any], iterator)
            while True:
                try:
                    wait_timeout, timeout_reason[0] = self._stream_timeout_budget(
                        provider_context,
                        idle_timeout_s,
                        idle_deadline_monotonic=first_sdk_chunk_deadline,
                    )
                    chunk: Any = await asyncio.wait_for(
                        stream_iter.__anext__(),
                        timeout=wait_timeout,
                    )
                except StopAsyncIteration:
                    break
                first_sdk_chunk_deadline = None
                chunks.append(chunk)
                if chunk.choices:
                    delta_obj = chunk.choices[0].delta
                    finish_reason_value = getattr(
                        chunk.choices[0], "finish_reason", None
                    )
                    if (
                        isinstance(finish_reason_value, str)
                        and finish_reason_value.strip()
                    ):
                        observed_terminal_chunk = True
                    raw_delta_content = getattr(delta_obj, "content", None)
                    if on_content_delta:
                        # Mistral streams content as a list of {"type":"thinking",
                        # ...} + {"type":"text",...} blocks. Extract just the
                        # text portion before invoking the callback so callers
                        # never see non-string content.
                        text = self._extract_text_content(raw_delta_content)
                        if text:
                            if content_is_text:
                                await on_content_delta(text)
                            else:
                                content_prefix += text
                                candidate = content_prefix.lstrip()
                                if candidate and not (
                                    _TEXT_TOOL_CALL_PREFIX.startswith(candidate)
                                    or candidate.startswith(_TEXT_TOOL_CALL_PREFIX)
                                ):
                                    content_is_text = True
                                    await on_content_delta(content_prefix)
                                    content_prefix = ""
                    if on_thinking_delta:
                        reasoning = getattr(delta_obj, "reasoning_content", None) or getattr(
                            delta_obj, "reasoning", None,
                        )
                        r_text = self._extract_text_content(reasoning)
                        if not r_text:
                            # Mistral keeps the thinking trace inside the
                            # content array rather than a separate field.
                            r_text = self._extract_thinking_content(raw_delta_content)
                        if r_text:
                            await on_thinking_delta(r_text)
                    if on_tool_call_delta:
                        for idx, tool_delta in enumerate(
                            getattr(delta_obj, "tool_calls", None) or []
                        ):
                            fn = _get(tool_delta, "function")
                            tool_index = _get(tool_delta, "index")
                            await on_tool_call_delta({
                                "index": tool_index if tool_index is not None else idx,
                                "call_id": str(_get(tool_delta, "id") or ""),
                                "name": str(_get(fn, "name") or "") if fn is not None else "",
                                "arguments_delta": (
                                    str(_get(fn, "arguments") or "") if fn is not None else ""
                                ),
                            })
                        function_call = getattr(delta_obj, "function_call", None)
                        if function_call:
                            await on_tool_call_delta({
                                "index": 0,
                                "call_id": "",
                                "name": str(_get(function_call, "name") or ""),
                                "arguments_delta": str(_get(function_call, "arguments") or ""),
                            })
            result = self._parse_chunks(chunks)
            incomplete_auxiliary = (
                provider_context is not None
                and provider_context.source_summary_mode is not None
                and not observed_terminal_chunk
            )
            if incomplete_auxiliary:
                result.finish_reason = "error"
                result.error_kind = "summary_incomplete_stream"
            if (
                on_content_delta
                and content_prefix
                and result.error_kind != "malformed_tool_output"
                and result.content
                and not result.content.lstrip().startswith(_TEXT_TOOL_CALL_PREFIX)
            ):
                # Flush an ambiguous literal prefix (e.g. '<') or visible text
                # remaining after a successfully normalized JSON tool block.
                await on_content_delta(result.content)
            if result.finish_reason != "error":
                result.local_usage_receipt = self._make_local_usage_receipt(
                    body,
                    provider_context,
                )
            return result
        except asyncio.CancelledError:
            preserve_cleanup_outcome = True
            raise
        except asyncio.TimeoutError:
            has_summary_policy = (
                provider_context is not None
                and provider_context.source_summary_mode is not None
            )
            if has_summary_policy:
                reason = timeout_reason[0]
                message = f"Error calling LLM: {reason}"
            else:
                reason = "timeout"
                message = (
                    f"Error calling LLM: stream stalled for more than "
                    f"{idle_timeout_s:g} seconds"
                )
            return LLMResponse(
                content=message,
                finish_reason="error",
                error_kind=reason,
            )
        except ProviderRequestRejected:
            preserve_cleanup_outcome = True
            raise
        except Exception as e:
            overflow = self._backend_context_overflow(e)
            if overflow is not None:
                raise overflow from e
            return self._handle_error(e, spec=self._spec, api_base=self.api_base)
        finally:
            await self._close_sdk_stream(
                stream_iter,
                chat_stream,
                preserve_active_error=preserve_cleanup_outcome,
                deadline_monotonic=(
                    provider_context.request_deadline_monotonic
                    if provider_context is not None
                    else None
                ),
            )

    def get_default_model(self) -> str:
        return self.default_model
