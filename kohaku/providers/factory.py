"""Create LLM providers from config."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kohaku.config.schema import Config, InlineFallbackConfig, ModelPresetConfig, ProviderConfig
from kohaku.providers.base import GenerationSettings, LLMProvider
from kohaku.providers.capabilities import ModelCapabilities
from kohaku.providers.fallback_provider import FallbackProvider
from kohaku.providers.oauth_credentials import CredentialOwner
from kohaku.providers.provider_policy import ProviderPolicy, resolve_provider_policy
from kohaku.providers.registry import (
    ProviderSpec,
    create_dynamic_spec,
    find_by_name,
    lowest_reasoning_effort,
    reasoning_effort_values_for,
)


@dataclass(frozen=True)
class ProviderSnapshot:
    provider: LLMProvider
    model: str
    context_window_tokens: int
    signature: tuple[object, ...]
    generation: GenerationSettings | None = None
    model_preset: str | None = None
    capabilities: ModelCapabilities | None = None
    policy: ProviderPolicy | None = None


@dataclass(frozen=True)
class _ProviderSetup:
    model: str
    provider_name: str
    provider_config: ProviderConfig | None
    spec: ProviderSpec | None
    backend: str
    policy: ProviderPolicy


def _provider_policy(
    spec: ProviderSpec | None,
    provider_config: ProviderConfig | None,
) -> ProviderPolicy:
    return resolve_provider_policy(
        spec.policy if spec is not None else None,
        request_accounting=(
            provider_config.request_accounting
            if provider_config is not None
            else None
        ),
        max_request_bytes=(
            provider_config.max_request_bytes
            if provider_config is not None
            else None
        ),
    )


def _resolve_model_preset(
    config: Config,
    *,
    preset_name: str | None = None,
    preset: ModelPresetConfig | None = None,
) -> ModelPresetConfig:
    return preset if preset is not None else config.resolve_preset(preset_name)


def provider_extra_headers(
    spec: ProviderSpec | None,
    provider_config: ProviderConfig | None,
) -> dict[str, str] | None:
    """Merge registry headers with the configured provider's overrides."""
    headers = dict(spec.default_extra_headers) if spec else {}
    if provider_config and provider_config.extra_headers:
        headers.update(provider_config.extra_headers)
    return headers or None


def _provider_spec_for_config(
    provider_name: str,
    provider_config: ProviderConfig | None,
) -> ProviderSpec | None:
    spec = find_by_name(provider_name)
    if spec is None and provider_config is not None and provider_config.api_base:
        return create_dynamic_spec(
            provider_name,
            display_name=provider_config.display_name or "",
            thinking_style=provider_config.thinking_style or "",
        )
    if (
        spec is not None
        and spec.name == "orcarouter"
        and provider_config is not None
        and provider_config.api_base
        and provider_config.api_base.rstrip("/").lower()
        != spec.default_api_base.rstrip("/").lower()
    ):
        # Before OrcaRouter became a built-in provider, this name was valid for a
        # dynamic custom provider. Preserve that provider's model-prefix behavior
        # when an existing config points the name at a different endpoint.
        return create_dynamic_spec(
            provider_name,
            display_name=provider_config.display_name or "",
            thinking_style=provider_config.thinking_style or "",
        )
    return spec


def _resolve_provider_setup(
    config: Config,
    *,
    preset: ModelPresetConfig,
    model: str | None = None,
) -> _ProviderSetup:
    """Resolve and validate provider configuration without constructing a client."""
    model = model or preset.model
    provider_name = config.get_provider_name(model, preset=preset)
    p = config.get_provider(model, preset=preset)
    if not provider_name:
        raise ValueError(f"No provider is configured for model '{model}'.")
    spec = _provider_spec_for_config(provider_name, p)
    if not spec and p:
        if not p.api_base:
            raise ValueError(f"Provider '{provider_name}' requires api_base in config.")
        spec = create_dynamic_spec(
            provider_name,
            display_name=(p.display_name or "") if p else "",
            thinking_style=(p.thinking_style or "") if p else "",
        )
    if spec and spec.is_transcription_only:
        raise ValueError(f"Provider '{provider_name}' only supports transcription.")
    backend = spec.backend if spec else "openai_compat"
    if p and p.proxy and backend not in {"openai_compat", "openai_codex", "xai_grok"}:
        raise ValueError(
            f"providers.{provider_name}.proxy is only supported for "
            "OpenAI-compatible providers, OpenAI Codex, and xAI Grok."
        )

    if backend == "azure_openai":
        if not p or not p.api_base:
            raise ValueError("Azure OpenAI requires api_base in config.")
    elif (
        backend == "openai_compat"
        and spec
        and spec.is_direct
        and not spec.default_api_base
        and not (p and p.api_base)
    ):
        raise ValueError(f"Provider '{provider_name}' requires api_base in config.")
    elif backend in {"anthropic", "openai_compat"} and not (
        backend == "openai_compat" and model.startswith("bedrock/")
    ):
        needs_key = not (p and p.effective_keys)
        exempt = spec and (spec.is_oauth or spec.is_local or spec.is_direct)
        if needs_key and not exempt:
            raise ValueError(f"No API key configured for provider '{provider_name}'.")

    return _ProviderSetup(
        model=model,
        provider_name=provider_name,
        provider_config=p,
        spec=spec,
        backend=backend,
        policy=_provider_policy(spec, p),
    )


def validate_provider_setup(
    config: Config,
    *,
    preset_name: str | None = None,
    preset: ModelPresetConfig | None = None,
    model: str | None = None,
) -> None:
    """Validate local provider/model settings without loading a provider client."""
    resolved = _resolve_model_preset(config, preset_name=preset_name, preset=preset)
    _resolve_provider_setup(
        config,
        preset=resolved,
        model=model,
    )


def _make_provider_core(
    config: Config,
    *,
    preset: ModelPresetConfig,
    model: str | None = None,
) -> LLMProvider:
    """Create a plain LLM provider without failover wrapping."""
    setup = _resolve_provider_setup(
        config,
        preset=preset,
        model=model,
    )
    model = setup.model
    provider_name = setup.provider_name
    p = setup.provider_config
    spec = setup.spec
    backend = setup.backend
    policy = setup.policy
    effective_key = p.effective_keys[0] if p and p.effective_keys else None
    data_root = config.runtime_data_dir
    credential_owner = None if data_root is None else CredentialOwner.from_data_root(data_root)

    if backend == "openai_codex":
        from kohaku.providers.openai_codex_provider import OpenAICodexProvider

        provider = OpenAICodexProvider(
            default_model=model,
            proxy=getattr(p, "proxy", None) if p else None,
            extra_body=p.extra_body if p else None,
            provider_name=provider_name,
            credential_owner=credential_owner,
        )
    elif backend == "xai_grok":
        from kohaku.providers.xai_grok_provider import XAIGrokProvider

        provider = XAIGrokProvider(
            default_model=model,
            proxy=getattr(p, "proxy", None) if p else None,
            extra_body=p.extra_body if p else None,
            provider_name=provider_name,
            credential_owner=credential_owner,
        )
    elif backend == "azure_openai":
        from kohaku.providers.azure_openai_provider import AzureOpenAIProvider

        if p is None or p.api_base is None:
            raise RuntimeError("validated Azure provider setup is missing api_base")
        provider = AzureOpenAIProvider(
            api_key=effective_key or "",
            api_base=p.api_base,
            default_model=model,
            provider_name=provider_name,
        )
    elif backend == "github_copilot":
        from kohaku.providers.github_copilot_provider import GitHubCopilotProvider

        provider = GitHubCopilotProvider(
            default_model=model, provider_name=provider_name, credential_owner=credential_owner,
        )
    elif backend == "antigravity_acp":
        from kohaku.providers.antigravity_provider import AntigravityACPProvider

        provider = AntigravityACPProvider(
            default_model=model, provider_name=provider_name,
        )
    elif backend == "anthropic":
        from kohaku.providers.anthropic_provider import AnthropicProvider

        provider = AnthropicProvider(
            api_key=effective_key,
            api_base=config.get_api_base(model, preset=preset),
            default_model=model,
            extra_headers=provider_extra_headers(spec, p),
            provider_name=provider_name,
        )
    elif backend == "bedrock":
        from kohaku.providers.bedrock_provider import BedrockProvider

        provider = BedrockProvider(
            api_key=effective_key,
            api_base=p.api_base if p else None,
            default_model=model,
            region=getattr(p, "region", None) if p else None,
            profile=getattr(p, "profile", None) if p else None,
            extra_body=p.extra_body if p else None,
            provider_name=provider_name,
            allow_process_bearer=bool(
                getattr(p, "allow_process_bearer", False) if p else False
            ),
        )
    else:
        from kohaku.providers.openai_compat_provider import OpenAICompatProvider

        def make_leaf(key: str | None) -> OpenAICompatProvider:
            return OpenAICompatProvider(
                api_key=key,
                api_base=config.get_api_base(model, preset=preset),
                default_model=model,
                extra_headers=provider_extra_headers(spec, p),
                spec=spec,
                extra_body=p.extra_body if p else None,
                api_type=p.api_type if p and provider_name == "openai" else "auto",
                supports_native_tool_search=bool(p and p.supports_native_tool_search),
                timeout=p.timeout if p else None,
                extra_query=p.extra_query if p else None,
                proxy=p.proxy if p else None,
                provider_name=provider_name,
                policy=policy,
            )
        keys = p.effective_keys if p else []
        if keys and p is not None and (len(keys) > 1 or p.rate_limit > 0):
            from kohaku.providers.pooled_provider import PooledProvider
            provider = PooledProvider([make_leaf(key) for key in keys], keys, p.rate_limit)
        else:
            provider = make_leaf(effective_key)


    provider.generation = preset.to_generation_settings()
    return provider


def _inline_fallback_preset(
    primary: ModelPresetConfig,
    fallback: InlineFallbackConfig,
) -> ModelPresetConfig:
    return ModelPresetConfig(
        model=fallback.model,
        provider=fallback.provider,
        max_tokens=fallback.max_tokens if fallback.max_tokens is not None else primary.max_tokens,
        context_window_tokens=(
            fallback.context_window_tokens
            if fallback.context_window_tokens is not None
            else primary.context_window_tokens
        ),
        temperature=(
            fallback.temperature if fallback.temperature is not None else primary.temperature
        ),
        reasoning_effort=fallback.reasoning_effort,
    )


def _resolve_fallback_presets(config: Config, primary: ModelPresetConfig) -> list[ModelPresetConfig]:
    defaults = config.agents.defaults
    if defaults.fallback and defaults.fallback_models:
        raise ValueError("Configure either legacy fallback or fallback_models, not both")
    if not defaults.auto_fallback:
        return []
    if defaults.fallback:
        presets = [
            primary.model_copy(update={"model": entry.model, "provider": entry.provider})
            for entry in defaults.fallback
        ]
        return _deduplicate_fallback_presets(primary, presets)
    presets: list[ModelPresetConfig] = []
    for fallback in defaults.fallback_models:
        if isinstance(fallback, str):
            presets.append(config.model_presets[fallback])
        else:
            presets.append(_inline_fallback_preset(primary, fallback))
    return _deduplicate_fallback_presets(primary, presets)


def _deduplicate_fallback_presets(
    primary: ModelPresetConfig,
    fallbacks: list[ModelPresetConfig],
) -> list[ModelPresetConfig]:
    """Remove primary duplicates and repeated fallback entries in stable order.

    A session preset can be present in the global fallback list.  Replaying the
    primary model there only repeats the same authentication or quota failure;
    duplicate fallback entries have the same problem.
    """
    primary_key = (primary.model, primary.provider)
    seen = {primary_key}
    unique: list[ModelPresetConfig] = []
    for fallback in fallbacks:
        key = (fallback.model, fallback.provider)
        if key in seen:
            continue
        seen.add(key)
        unique.append(fallback)
    return unique


def _with_lowest_preset_effort(
    config: Config, preset: ModelPresetConfig, model: str | None = None,
) -> ModelPresetConfig:
    model = model or preset.model
    provider_name = config.get_provider_name(model, preset=preset) or preset.provider
    if provider_name == "local_manager":
        from kohaku.providers.model_catalog import (
            discover_provider_models,
            peek_discovered_reasoning_efforts,
        )

        if peek_discovered_reasoning_efforts(provider_name, model) is None:
            spec = find_by_name(provider_name)
            settings = config.get_provider(model, preset=preset)
            if spec is not None and settings is not None:
                discover_provider_models(spec, settings, provider_key=provider_name, timeout=1.0)
    if preset.reasoning_effort:
        return preset
    effort = lowest_reasoning_effort(reasoning_effort_values_for(provider_name, model))
    return preset.model_copy(update={"reasoning_effort": effort}) if effort else preset


def make_provider(
    config: Config,
    *,
    preset_name: str | None = None,
    preset: ModelPresetConfig | None = None,
    model: str | None = None,
) -> LLMProvider:
    """Create the LLM provider implied by config.

    When *model* is given, it overrides the resolved/preset model — used by
    the failover path to create providers for fallback models.
    """
    resolved = _resolve_model_preset(config, preset_name=preset_name, preset=preset)
    fallback_presets = _resolve_fallback_presets(config, resolved)
    named_presets = {id(configured) for configured in config.model_presets.values()}
    if id(resolved) in named_presets:
        resolved = _with_lowest_preset_effort(config, resolved, model)
    fallback_presets = [
        _with_lowest_preset_effort(config, fallback) if id(fallback) in named_presets else fallback
        for fallback in fallback_presets
    ]
    provider = _make_provider_core(config, preset=resolved, model=model)

    if fallback_presets:
        wrapper = FallbackProvider
        if config.agents.defaults.fallback:
            from kohaku.providers.legacy_fallback_provider import LegacyFallbackProvider
            wrapper = LegacyFallbackProvider
        provider = wrapper(
            primary=provider,
            fallback_presets=fallback_presets,
            provider_factory=lambda fb: _make_provider_core(config, preset=fb),
            primary_context_window_tokens=resolved.context_window_tokens,
        )

    return provider


def build_unconfigured_provider_snapshot(config: Config, setup_error: str) -> ProviderSnapshot:
    """Build a non-networking runtime so the WebUI can collect first-time setup."""
    from kohaku.providers.unconfigured_provider import UnconfiguredProvider

    preset = config.resolve_preset()
    provider = UnconfiguredProvider(preset.model)
    provider.generation = preset.to_generation_settings()
    return ProviderSnapshot(
        provider=provider,
        model=preset.model,
        context_window_tokens=preset.context_window_tokens,
        signature=("unconfigured", setup_error, preset.model),
        generation=provider.generation,
        capabilities=provider.model_capabilities(
            preset.model,
            context_window_tokens=preset.context_window_tokens,
            max_output_tokens=preset.output_token_budget,
        ),
        policy=ProviderPolicy(),
    )


def provider_signature(
    config: Config,
    *,
    preset_name: str | None = None,
    preset: ModelPresetConfig | None = None,
) -> tuple[object, ...]:
    """Return the config fields that affect the active provider chain."""
    resolved = _resolve_model_preset(config, preset_name=preset_name, preset=preset)
    p = config.get_provider(resolved.model, preset=resolved)
    fallback_presets = _resolve_fallback_presets(config, resolved)

    def _fallback_signature(fallback: ModelPresetConfig) -> tuple[object, ...]:
        fp = config.get_provider(fallback.model, preset=fallback)
        provider_name = config.get_provider_name(fallback.model, preset=fallback)
        spec = _provider_spec_for_config(provider_name, fp) if provider_name else None
        return (
            fallback.model,
            fallback.provider,
            provider_name,
            config.get_api_key(fallback.model, preset=fallback),
            config.get_api_base(fallback.model, preset=fallback),
            provider_extra_headers(spec, fp),
            fp.extra_body if fp else None,
            fp.api_type if fp else "auto",
            fp.extra_query if fp else None,
            getattr(fp, "region", None) if fp else None,
            getattr(fp, "profile", None) if fp else None,
            fallback.max_tokens,
            fallback.temperature,
            fallback.reasoning_effort,
            fallback.context_window_tokens,
            getattr(fp, "proxy", None) if fp else None,
            fp.thinking_style if fp else None,
            tuple(fp.effective_keys) if fp else (),
            fp.rate_limit if fp else 0,
            fp.timeout if fp else None,
            _provider_policy(spec, fp).signature(),
        )

    provider_name = config.get_provider_name(resolved.model, preset=resolved)
    primary_spec = (
        _provider_spec_for_config(provider_name, p) if provider_name else None
    )
    return (
        resolved.model,
        resolved.provider,
        provider_name,
        config.get_api_key(resolved.model, preset=resolved),
        config.get_api_base(resolved.model, preset=resolved),
        provider_extra_headers(primary_spec, p),
        p.extra_body if p else None,
        p.api_type if p else "auto",
        p.extra_query if p else None,
        getattr(p, "region", None) if p else None,
        getattr(p, "profile", None) if p else None,
        resolved.max_tokens,
        resolved.temperature,
        resolved.reasoning_effort,
        resolved.context_window_tokens,
        getattr(p, "proxy", None) if p else None,
        p.thinking_style if p else None,
        tuple(p.effective_keys) if p else (),
        p.rate_limit if p else 0,
        p.timeout if p else None,
        "legacy" if config.agents.defaults.fallback else "upstream",
        _provider_policy(primary_spec, p).signature(),
        tuple(_fallback_signature(fallback) for fallback in fallback_presets),
    )


def build_provider_snapshot(
    config: Config,
    *,
    preset_name: str | None = None,
    preset: ModelPresetConfig | None = None,
) -> ProviderSnapshot:
    resolved = _resolve_model_preset(config, preset_name=preset_name, preset=preset)
    selected_preset = (
        config.agents.defaults.model_preset
        if preset_name is None and preset is None
        else preset_name
    )
    provider = make_provider(config, preset=resolved)
    p = config.get_provider(resolved.model, preset=resolved)
    provider_name = config.get_provider_name(resolved.model, preset=resolved)
    spec = _provider_spec_for_config(provider_name, p) if provider_name else None
    return ProviderSnapshot(
        provider=provider,
        model=resolved.model,
        # Budget the selected model against its configured capacity. A fallback
        # gets its own context window when the wrapper invokes that leaf.
        context_window_tokens=resolved.context_window_tokens,
        signature=provider_signature(config, preset=resolved),
        generation=provider.generation,
        model_preset=selected_preset,
        capabilities=provider.model_capabilities(
            resolved.model,
            context_window_tokens=resolved.context_window_tokens,
            max_output_tokens=resolved.output_token_budget,
        ),
        policy=_provider_policy(spec, p),
    )


def load_provider_snapshot(
    config_path: Path | None = None,
    *,
    preset_name: str | None = None,
) -> ProviderSnapshot:
    from kohaku.config.loader import load_config, resolve_config_env_vars

    return build_provider_snapshot(
        resolve_config_env_vars(
            load_config(config_path),
            config_path=config_path,
        ),
        preset_name=preset_name,
    )
