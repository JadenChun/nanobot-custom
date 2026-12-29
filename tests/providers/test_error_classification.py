"""Comprehensive matrix for unified provider error classification and soft admission."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from kohaku.providers.base import LLMProvider, LLMResponse, ProviderCallContext
from kohaku.providers.error_classification import classify_error_fields, classify_provider_error
from kohaku.providers.openai_compat_provider import OpenAICompatProvider
from kohaku.providers.provider_policy import ProviderPolicy
from kohaku.providers.registry import ProviderSpec
from kohaku.providers.request_budget import (
    BackendContextOverflow,
    FinalizedRequestBudgetExceeded,
    ProviderRequestLimits,
    RequestPayloadBytesExceeded,
    TransportIdentity,
    validate_finalized_request,
)


@pytest.mark.parametrize(
    ("status", "code", "error_type", "content"),
    [
        # OpenAI / Codex / Azure / Copilot
        (400, "context_length_exceeded", "invalid_request_error", "Your input exceeds the context window"),
        (400, "model_context_window_exceeded", None, "model_context_window_exceeded"),
        (400, None, None, "This model's maximum context length is 128000 tokens."),
        (400, None, None, "Please reduce the length of the messages."),
        # Anthropic / Bedrock
        (400, None, "invalid_request_error", "prompt is too long: 210000 tokens > 200000 maximum"),
        (400, None, None, "Input is too long for requested model."),
        (400, None, None, "number of input tokens exceeds maximum length"),
        (400, None, None, "too many input tokens"),
        (413, None, "request_too_large", "Request exceeds maximum size"),
        # llama.cpp / Strata / Ollama / vLLM / TGI / SGLang
        (400, None, "exceed_context_size_error", "request exceeds the available context size"),
        (400, None, None, "Prompt size is greater than the context length"),
        (400, None, None, "Context window exceeded"),
        (400, None, None, "maximum prompt length is 32768"),
        # Zhipu / DashScope / Moonshot / DeepSeek / OpenRouter / Gemini / xAI / DeepInfra / Together
        (400, "1261", None, "prompt error"),
        (400, None, None, "Range of input length should be [1, 32768]"),
        (400, None, None, "exceeded model token limit"),
        (400, None, None, "The input token count (150000) exceeds the maximum allowed (128000)"),
        (400, None, None, "requested input length 150000 exceeds maximum"),
        (400, None, None, "context window exceeds limit"),
        (400, None, None, "token limit exceeded"),
        (400, None, None, "prompt 超长"),
    ],
)
def test_cross_provider_context_overflow_matrix(
    status: int,
    code: str | None,
    error_type: str | None,
    content: str,
) -> None:
    classified = classify_error_fields(
        status_code=status,
        error_code=code,
        error_type=error_type,
        content=content,
    )
    assert classified.category == "context_overflow"
    assert classified.context_overflow is True
    assert classified.retryable is False
    assert classified.fallbackable is False

    overflow = BackendContextOverflow.from_report(status, code, error_type, content)
    assert isinstance(overflow, BackendContextOverflow)
    assert overflow.verified is True


@pytest.mark.parametrize(
    ("status", "content"),
    [
        (429, "Throttling error: too many input tokens per minute"),
        (503, "Service Unavailable: prompt token rate limit"),
        (429, "rate_limit exceeded: too many tokens"),
        (429, "Too many requests; reduce tokens per minute"),
        (400, "max_tokens must be less than 8192"),
        (429, "Too many tokens per day, please wait"),
    ],
)
def test_overflow_exclusions_prevent_rate_limit_misclassification(
    status: int,
    content: str,
) -> None:
    classified = classify_error_fields(status_code=status, content=content)
    assert classified.context_overflow is False
    assert BackendContextOverflow.from_report(status, None, None, content) is None


@pytest.mark.parametrize("status", [500, 502, 504, 520, 522, 524])
def test_server_and_cloudflare_errors_are_retryable_and_fallbackable(status: int) -> None:
    classified = classify_provider_error(
        LLMResponse(content=f"HTTP {status}", finish_reason="error", error_status_code=status),
    )
    assert classified.category == "server_error"
    assert classified.retryable is True
    assert classified.fallbackable is True
    assert classified.legacy_quota_fallbackable is False
    assert classified.rotatable is False


def test_orthogonal_wrapper_policies_for_auth_quota_overloaded_and_rate_limit() -> None:
    auth = classify_provider_error(
        LLMResponse(content="invalid api key", finish_reason="error", error_status_code=401),
    )
    assert auth.category == "auth"
    assert auth.retryable is False
    assert auth.fallbackable is True
    assert auth.legacy_quota_fallbackable is False
    assert auth.rotatable is False

    quota = classify_provider_error(
        LLMResponse(content="payment required", finish_reason="error", error_status_code=402),
    )
    assert quota.category == "quota_billing"
    assert quota.retryable is False
    assert quota.fallbackable is True
    assert quota.legacy_quota_fallbackable is True
    assert quota.rotatable is True

    rate = classify_provider_error(
        LLMResponse(
            content="rate limit exceeded",
            finish_reason="error",
            error_status_code=429,
            error_retry_after_s=3.5,
        ),
    )
    assert rate.category == "rate_limit"
    assert rate.retryable is True
    assert rate.fallbackable is True
    assert rate.legacy_quota_fallbackable is True
    assert rate.rotatable is True
    assert rate.retry_after_s == 3.5

    overloaded = classify_provider_error(
        LLMResponse(content="server overloaded", finish_reason="error", error_status_code=503),
    )
    assert overloaded.category == "overloaded"
    assert overloaded.retryable is True
    assert overloaded.fallbackable is True
    assert overloaded.rotatable is True


def test_compat_overflow_works_under_default_strict_policy() -> None:
    spec = ProviderSpec(name="vllm_custom", keywords=(), env_key="", policy=ProviderPolicy())
    provider = OpenAICompatProvider(
        api_key="fixture",
        api_base="http://vllm.test/v1",
        default_model="qwen",
        provider_name="vllm_custom",
        spec=spec,
    )
    assert provider.policy.overflow_detection == "strict"
    err = SimpleNamespace(
        status_code=400,
        body={"code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": 200_000, "n_ctx": 131_072},
    )
    overflow = provider._backend_context_overflow(err)
    assert isinstance(overflow, BackendContextOverflow)
    assert overflow.n_prompt_tokens == 200_000
    assert overflow.n_ctx == 131_072


@pytest.mark.asyncio
async def test_text_only_413_skips_image_retry_and_surfaces_for_overflow_recovery() -> None:
    class TextOnly413Provider(LLMProvider):
        def __init__(self) -> None:
            super().__init__(provider_name="fixture")
            self.calls = 0

        def get_default_model(self) -> str:
            return "fixture"

        async def chat(self, messages, **_kwargs) -> LLMResponse:
            self.calls += 1
            return LLMResponse(
                content="Request Entity Too Large",
                finish_reason="error",
                error_status_code=413,
            )

    provider = TextOnly413Provider()
    response = await provider.chat_with_retry(messages=[{"role": "user", "content": "huge text"}])
    assert provider.calls == 1
    assert response.error_status_code == 413
    overflow = BackendContextOverflow.from_report(
        response.error_status_code, response.error_code, response.error_type, response.content,
    )
    assert isinstance(overflow, BackendContextOverflow)


def test_soft_token_admission_skips_token_limit_but_still_enforces_payload_bytes() -> None:
    identity = TransportIdentity("anthropic", "anthropic_messages", "claude-sonnet-4-5")
    # Borderline overage (~1.05x window) on an uncertain compatibility estimator
    # should be soft-admitted, while gross overages and payload byte limits still fail.
    borderline_body = {
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": "word " * 165}],
    }
    gross_body = {
        "model": "claude-sonnet-4-5",
        "messages": [{"role": "user", "content": "word " * 1_000}],
    }

    strict_limits = ProviderRequestLimits(total_tokens=200, completion_reserve_tokens=0, safety_buffer_tokens=0)
    with pytest.raises(FinalizedRequestBudgetExceeded):
        validate_finalized_request(identity, borderline_body, strict_limits)

    soft_limits = ProviderRequestLimits(
        total_tokens=200,
        completion_reserve_tokens=0,
        safety_buffer_tokens=0,
        soft_token_admission=True,
    )
    measurement = validate_finalized_request(identity, borderline_body, soft_limits)
    assert not measurement.fits

    with pytest.raises(FinalizedRequestBudgetExceeded):
        validate_finalized_request(identity, gross_body, soft_limits)

    with pytest.raises(RequestPayloadBytesExceeded):
        validate_finalized_request(identity, borderline_body, soft_limits, max_request_bytes=100)


def test_estimated_compat_soft_admission_allows_borderline_but_blocks_excess_and_aux() -> None:
    from kohaku.providers.registry import find_by_name

    spec = find_by_name("local_manager")
    assert spec is not None
    provider = OpenAICompatProvider(
        api_key="fixture-key",
        api_base="http://manager.test/v1",
        default_model="muse-test",
        provider_name="local_manager",
        spec=spec,
    )
    identity = TransportIdentity("local_manager", "openai_chat_completions", "muse-test")
    # Measure exact estimated_compat token count first so the window bounds are deterministic.
    borderline_body = {
        "model": "muse-test",
        "messages": [{"role": "user", "content": "alpha beta gamma " * 40}],
    }
    probe = validate_finalized_request(
        identity,
        borderline_body,
        ProviderRequestLimits(total_tokens=10_000, completion_reserve_tokens=0, safety_buffer_tokens=0),
        policy="estimated_compat",
    )
    assert probe.source == "estimated_compat"
    # Window slightly below measured input tokens (~1.05x window).
    borderline_window = probe.input_tokens - max(1, probe.input_tokens // 20)
    gross_window = max(1, probe.input_tokens // 2)

    strict_limits = ProviderRequestLimits(
        total_tokens=borderline_window,
        completion_reserve_tokens=0,
        safety_buffer_tokens=0,
    )
    soft_limits = ProviderRequestLimits(
        total_tokens=borderline_window,
        completion_reserve_tokens=0,
        safety_buffer_tokens=0,
        soft_token_admission=True,
    )
    gross_soft_limits = ProviderRequestLimits(
        total_tokens=gross_window,
        completion_reserve_tokens=0,
        safety_buffer_tokens=0,
        soft_token_admission=True,
    )

    with pytest.raises(FinalizedRequestBudgetExceeded):
        validate_finalized_request(identity, borderline_body, strict_limits, policy="estimated_compat")
    admitted = validate_finalized_request(identity, borderline_body, soft_limits, policy="estimated_compat")
    assert not admitted.fits
    with pytest.raises(FinalizedRequestBudgetExceeded):
        validate_finalized_request(identity, borderline_body, gross_soft_limits, policy="estimated_compat")

    # OpenAICompatProvider honors soft admission for main requests, not auxiliary summaries.
    with pytest.raises(FinalizedRequestBudgetExceeded):
        provider.validate_finalized_request(
            borderline_body,
            transport="openai_chat_completions",
            model="muse-test",
            provider_context=ProviderCallContext(request_limits=strict_limits),
            policy="estimated_compat",
        )
    provider_admitted = provider.validate_finalized_request(
        borderline_body,
        transport="openai_chat_completions",
        model="muse-test",
        provider_context=ProviderCallContext(request_limits=soft_limits),
        policy="estimated_compat",
    )
    assert provider_admitted is not None and not provider_admitted.fits
    with pytest.raises(FinalizedRequestBudgetExceeded):
        provider.validate_finalized_request(
            borderline_body,
            transport="openai_chat_completions",
            model="muse-test",
            provider_context=ProviderCallContext(request_limits=gross_soft_limits),
            policy="estimated_compat",
        )
    aux_body = {**borderline_body, "max_tokens": 0}
    with pytest.raises(FinalizedRequestBudgetExceeded):
        provider.validate_finalized_request(
            aux_body,
            transport="openai_chat_completions",
            model="muse-test",
            provider_context=ProviderCallContext(
                request_limits=soft_limits,
                source_summary_mode="canonical",
            ),
            completion_reserve_tokens=0,
            policy="estimated_compat",
        )


@pytest.mark.asyncio
async def test_run_with_retry_clamps_sleep_to_request_deadline(monkeypatch) -> None:
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr("kohaku.providers.base.asyncio.sleep", fake_sleep)

    class TransientProvider(LLMProvider):
        def __init__(self) -> None:
            super().__init__(provider_name="fixture")
            self.calls = 0

        def get_default_model(self) -> str:
            return "fixture"

        async def chat(self, messages, **_kwargs) -> LLMResponse:
            self.calls += 1
            return LLMResponse(
                content="HTTP 520",
                finish_reason="error",
                error_status_code=520,
                error_retry_after_s=30.0,
            )

    provider = TransientProvider()
    now = asyncio.get_running_loop().time()
    ctx = ProviderCallContext(request_deadline_monotonic=now + 0.5)
    await provider.chat_with_retry(
        messages=[{"role": "user", "content": "hi"}],
        provider_context=ctx,
    )
    assert all(delay <= 0.6 for delay in delays)


def test_numeric_substring_in_client_error_or_overflow_is_not_misclassified() -> None:
    from kohaku.providers.error_classification import rotation_cooldown_s

    # HTTP 400 containing "50000" must NOT be treated as HTTP 500 or retryable.
    client_resp = LLMResponse(
        content="Invalid parameter: max_tokens=50000 exceeds allowed range",
        finish_reason="error",
        error_status_code=400,
    )
    client_err = classify_provider_error(client_resp)
    assert client_err.category == "invalid_request"
    assert client_err.retryable is False
    assert client_err.rotatable is False
    assert rotation_cooldown_s(client_resp) is None

    # Context overflow mentioning "150300" must NOT trigger 503 rotation cooldown.
    overflow_resp = LLMResponse(
        content="Prompt length 150300 tokens exceeds maximum context length 128000",
        finish_reason="error",
        error_status_code=400,
    )
    overflow_err = classify_provider_error(overflow_resp)
    assert overflow_err.category == "context_overflow"
    assert overflow_err.context_overflow is True
    assert overflow_err.retryable is False
    assert overflow_err.rotatable is False
    assert rotation_cooldown_s(overflow_resp) is None

    # Auth error (401) must never be rotated with a transient cooldown.
    auth_resp = LLMResponse(
        content="Unauthorized: invalid api key (ref 50301)",
        finish_reason="error",
        error_status_code=401,
    )
    auth_err = classify_provider_error(auth_resp)
    assert auth_err.category == "auth"
    assert auth_err.retryable is False
    assert auth_err.rotatable is False
    assert rotation_cooldown_s(auth_resp) is None


def test_anthropic_529_overloaded_and_codex_friendly_overflow_classification() -> None:
    from kohaku.providers.error_classification import rotation_cooldown_s

    overloaded_resp = LLMResponse(
        content="API overloaded_error",
        finish_reason="error",
        error_status_code=529,
        error_type="overloaded_error",
    )
    overloaded = classify_provider_error(overloaded_resp)
    assert overloaded.category == "overloaded"
    assert overloaded.retryable is True
    assert overloaded.rotatable is True
    cooldown = rotation_cooldown_s(overloaded_resp)
    assert cooldown is not None and cooldown > 0

    codex_overflow = classify_provider_error(
        LLMResponse(
            content="Your input exceeds the context window of this model.",
            finish_reason="error",
            error_status_code=400,
        )
    )
    assert codex_overflow.category == "context_overflow"
    assert codex_overflow.context_overflow is True

    # BackendContextOverflow.from_report normalizes non-400 status codes so verified is True.
    normalized = BackendContextOverflow.from_report(
        500, None, None, "maximum context length exceeded",
    )
    assert normalized is not None
    assert normalized.verified is True
    assert normalized.status_code == 400
