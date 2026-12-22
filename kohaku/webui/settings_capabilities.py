"""Capability settings domain logic for Web, media, network, and API features."""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Literal, TypedDict, cast

import httpx

from kohaku.agent.browser_host import current_host
from kohaku.agent.tools.web import SEARCH_PROVIDER_OPTIONS
from kohaku.api.runtime import ApiRuntime, ApiStartOptions
from kohaku.audio.local_stt import (
    LOCAL_MODEL_IDS,
    LOCAL_MODELS,
    device_label,
    get_local_installer,
    list_local_devices,
    local_runtime_status,
    normalize_device,
    runtime_installed,
)
from kohaku.audio.transcription import resolve_transcription_config
from kohaku.audio.transcription_registry import (
    get_transcription_provider,
    resolve_transcription_provider,
    transcription_provider_names,
)
from kohaku.config.schema import Config
from kohaku.optional_features import (
    OptionalFeatureError,
    extra_installed,
    optional_dependency_groups,
)
from kohaku.providers.image_generation import (
    get_image_gen_provider,
    image_gen_provider_names,
)
from kohaku.providers.registry import find_by_name
from kohaku.security.network import is_loopback_host
from kohaku.webui.settings_contracts import (
    QueryParams,
    SettingsRequest,
    SettingsRouteResult,
    WebUISettingsError,
    parse_bool,
    query_first,
    query_first_alias,
)
from kohaku.webui.settings_models import (
    OAuthStatusReader,
    mask_secret_hint,
    provider_configured_for_settings,
)
from kohaku.webui.workspaces import (
    read_webui_default_access_mode,
)

if TYPE_CHECKING:
    from kohaku.webui.settings_services import WebUISettingsServices

SettingsOperation = Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class CapabilitySettingsOperations:
    update_web_search: SettingsOperation
    update_api: SettingsOperation
    update_image: SettingsOperation
    update_transcription: SettingsOperation
    update_network: SettingsOperation
    nanobot_features_action: SettingsOperation
    api_runtime: Callable[[], ApiRuntime]
    reload_image: Callable[[], Awaitable[dict[str, Any]]]


class CapabilitySettingsPayload(TypedDict):
    web_search: dict[str, Any]
    web: dict[str, Any]
    api: dict[str, Any]
    observability: dict[str, Any]
    image_generation: dict[str, Any]
    transcription: dict[str, Any]


_WEB_SEARCH_PROVIDER_OPTIONS = SEARCH_PROVIDER_OPTIONS
_WEB_SEARCH_PROVIDER_BY_NAME = {
    provider["name"]: provider for provider in _WEB_SEARCH_PROVIDER_OPTIONS
}
_WEB_FETCH_PROVIDERS = frozenset({"auto", "tinyfish", "jina", "local"})
_IMAGE_GENERATION_ASPECT_RATIOS = {
    "1:1",
    "3:4",
    "9:16",
    "4:3",
    "16:9",
    "3:2",
    "2:3",
    "21:9",
}


def _image_generation_provider_rows(
    config: Config,
    *,
    oauth_status: OAuthStatusReader,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in image_gen_provider_names():
        image_provider = get_image_gen_provider(name)
        spec = find_by_name(name)
        provider_config = getattr(config.providers, name, None)
        configured = (
            provider_configured_for_settings(spec, provider_config, oauth_status)
            if spec is not None and provider_config is not None
            else bool(getattr(provider_config, "api_key", None))
        )
        rows.append(
            {
                "name": name,
                "label": spec.label if spec is not None else name,
                "configured": configured,
                "auth_type": "oauth" if spec is not None and spec.is_oauth else "api_key",
                "api_key_hint": mask_secret_hint(getattr(provider_config, "api_key", None)),
                "api_base": getattr(provider_config, "api_base", None),
                "default_api_base": (
                    spec.default_api_base if spec and spec.default_api_base else None
                ),
                "models": list(image_provider.model_options) if image_provider else [],
                "default_model": (
                    image_provider.model_options[0]
                    if image_provider and image_provider.model_options
                    else None
                ),
            }
        )
    return rows


def _transcription_provider_rows(config: Config) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in transcription_provider_names():
        stt_spec = get_transcription_provider(name)
        if stt_spec is not None and stt_spec.local:
            rows.append(
                {
                    "name": name,
                    "label": stt_spec.label or name,
                    "configured": runtime_installed(),
                    "local": True,
                    "api_key_hint": None,
                    "api_base": None,
                    "default_api_base": None,
                }
            )
            continue
        spec = find_by_name(name)
        provider_config = getattr(config.providers, name, None)
        rows.append(
            {
                "name": name,
                "label": spec.label if spec is not None else name,
                "configured": bool(getattr(provider_config, "api_key", None)),
                "api_key_hint": mask_secret_hint(getattr(provider_config, "api_key", None)),
                "api_base": getattr(provider_config, "api_base", None),
                "default_api_base": (
                    spec.default_api_base if spec and spec.default_api_base else None
                ),
            }
        )
    return rows


def _local_model_rows() -> list[dict[str, Any]]:
    return [
        {
            "id": spec.id,
            "label": spec.label,
            "download_mb": spec.download_mb,
            "memory_mb": spec.memory_mb,
            "recommended": spec.recommended,
        }
        for spec in LOCAL_MODELS
    ]


def _local_transcription_settings(config: Config) -> dict[str, Any]:
    local = config.transcription.local
    return {
        "device": local.device,
        "threads": local.threads,
        "idle_unload_minutes": local.idle_unload_minutes,
        "installed": runtime_installed(),
        "models": _local_model_rows(),
    }


async def local_transcription_status_payload(
    config: Config,
    *,
    refresh: bool = False,
) -> dict[str, Any]:
    """Runtime, hardware and engine state for the local speech engine."""
    devices, source = await list_local_devices(refresh=refresh)
    selected = config.transcription.local.device
    return {
        "runtime": dict(local_runtime_status()),
        "devices": [
            {**device, "label": device_label(str(device.get("id")), devices)}
            for device in devices
        ],
        "device_source": source,
        "selected_device": selected,
        "selected_device_available": any(device.get("id") == selected for device in devices),
        "models": _local_model_rows(),
    }


def _comfy_mcp_status(config: Config) -> dict[str, Any]:
    server = config.tools.mcp_servers.get("comfy")
    if server is None:
        return {
            "configured": False,
            "reachable": False,
            "base_url": None,
            "server_name": None,
            "command": None,
            "tool_timeout": None,
            "enabled_tools": [],
        }

    base_url = (server.env.get("COMFY_AGENT_COMFY_URL") or "http://127.0.0.1:8188").rstrip("/")
    reachable = False
    try:
        response = httpx.get(f"{base_url}/system_stats", timeout=1.0, follow_redirects=False)
        reachable = response.status_code == 200
    except (httpx.HTTPError, OSError, ValueError):
        reachable = False

    return {
        "configured": True,
        "reachable": reachable,
        "base_url": base_url,
        "server_name": "comfy",
        "command": server.command or None,
        "tool_timeout": server.tool_timeout,
        "enabled_tools": list(server.enabled_tools),
    }


def _browser_session_status(config: Config) -> dict[str, Any]:
    browser = config.tools.agent_browser
    cdp_url = (browser.cdp_url or "").strip().rstrip("/")
    attached = False
    if cdp_url:
        try:
            response = httpx.get(f"{cdp_url}/json/version", timeout=0.5)
            attached = response.status_code == 200
        except (httpx.HTTPError, OSError, ValueError):
            attached = False
    return {
        "cdp_url": cdp_url,
        "attached": attached,
        "pin_tab": browser.pin_tab,
        "session": browser.session,
        "launch_command": browser.launch_command,
        "launch_wait_seconds": browser.launch_wait_seconds,
        "target": browser.target,
        "desktop_available": current_host() is not None,
    }


def capability_settings_payload(
    config: Config,
    *,
    oauth_status: OAuthStatusReader,
) -> CapabilitySettingsPayload:
    search_config = config.tools.web.search
    image_config = config.tools.image_generation
    transcription = resolve_transcription_config(config)
    search_provider = (
        search_config.provider
        if search_config.provider in _WEB_SEARCH_PROVIDER_BY_NAME
        else "duckduckgo"
    )
    image_providers = _image_generation_provider_rows(config, oauth_status=oauth_status)
    selected_image_provider = next(
        (
            provider
            for provider in image_providers
            if provider["name"] == image_config.provider
        ),
        None,
    )
    return {
        "web_search": {
            "provider": search_provider,
            "api_key_hint": mask_secret_hint(search_config.api_key),
            "base_url": search_config.base_url or None,
            "max_results": search_config.max_results,
            "timeout": search_config.timeout,
            "providers": list(_WEB_SEARCH_PROVIDER_OPTIONS),
        },
        "web": {
            "enable": config.tools.web.enable,
            "proxy": config.tools.web.proxy,
            "user_agent": config.tools.web.user_agent,
            "search": {
                "max_results": search_config.max_results,
                "timeout": search_config.timeout,
            },
            "fetch": {
                "use_jina_reader": config.tools.web.fetch.use_jina_reader,
                "provider": config.tools.web.fetch.provider,
            },
            "browser": _browser_session_status(config),
        },
        "api": {
            "host": config.api.host,
            "port": config.api.port,
            "timeout": config.api.timeout,
            "api_key_hint": mask_secret_hint(config.api.api_key),
        },
        "observability": {
            "provider": "langfuse",
            "configured": bool(
                os.environ.get("LANGFUSE_SECRET_KEY")
                and os.environ.get("LANGFUSE_PUBLIC_KEY")
            ),
            "base_url": os.environ.get("LANGFUSE_BASE_URL")
            or "https://cloud.langfuse.com",
        },
        "image_generation": {
            "enabled": image_config.enabled,
            "provider": image_config.provider,
            "provider_configured": bool(
                selected_image_provider and selected_image_provider["configured"]
            ),
            "model": image_config.model,
            "default_aspect_ratio": image_config.default_aspect_ratio,
            "default_image_size": image_config.default_image_size,
            "max_images_per_turn": image_config.max_images_per_turn,
            "save_dir": image_config.save_dir,
            "providers": image_providers,
            "comfy": _comfy_mcp_status(config),
        },
        "transcription": {
            "enabled": transcription.enabled,
            "provider": transcription.provider,
            "provider_configured": transcription.configured,
            "model": transcription.model,
            "language": transcription.language,
            "max_duration_sec": transcription.max_duration_sec,
            "max_upload_mb": transcription.max_upload_mb,
            "correct_text": transcription.correct_text,
            "providers": _transcription_provider_rows(config),
            "local": _local_transcription_settings(config),
        },
    }


def update_network_safety_settings(
    config: Config,
    query: QueryParams,
) -> tuple[bool, str | None]:
    raw_allow = (
        query_first_alias(
            query,
            "webui_allow_local_service_access",
            "webuiAllowLocalServiceAccess",
        )
        or query_first_alias(
            query,
            "allow_local_preview_access",
            "allowLocalPreviewAccess",
        )
    )
    raw_default_access_mode = query_first_alias(
        query,
        "webui_default_access_mode",
        "webuiDefaultAccessMode",
    )
    raw_auto_review = query_first_alias(
        query,
        "sandbox_auto_review",
        "sandboxAutoReview",
    )
    if raw_allow is None and raw_default_access_mode is None and raw_auto_review is None:
        raise WebUISettingsError(
            "webui_allow_local_service_access, webui_default_access_mode, or sandbox_auto_review is required"
        )

    changed = False
    if raw_allow is not None:
        allow_local = parse_bool(raw_allow, "webui_allow_local_service_access")
        if config.tools.webui_allow_local_service_access != allow_local:
            config.tools.webui_allow_local_service_access = allow_local
            changed = True

    if raw_auto_review is not None:
        auto_review = parse_bool(raw_auto_review, "sandbox_auto_review")
        if config.tools.permissions.sandbox_auto_review != auto_review:
            config.tools.permissions.sandbox_auto_review = auto_review
            changed = True

    default_access_mode: str | None = None
    if raw_default_access_mode is not None:
        default_access_mode = raw_default_access_mode.strip().lower()
        if default_access_mode == "restricted":
            default_access_mode = "default"
        if default_access_mode not in {"default", "full"}:
            raise WebUISettingsError(
                "webui_default_access_mode must be default or full"
            )
    return changed, default_access_mode


def update_web_search_settings(config: Config, query: QueryParams) -> tuple[bool, bool]:
    provider_name = (query_first(query, "provider") or "").strip().lower()
    provider_option = _WEB_SEARCH_PROVIDER_BY_NAME.get(provider_name)
    if provider_option is None:
        raise WebUISettingsError("unknown web search provider")

    search_config = config.tools.web.search
    web_config = config.tools.web
    previous_provider = search_config.provider
    changed = False
    restart_required = False

    def set_search_value(attr: str, value: object) -> None:
        nonlocal changed
        if getattr(search_config, attr) != value:
            setattr(search_config, attr, value)
            changed = True

    def set_fetch_value(attr: str, value: object) -> None:
        nonlocal changed
        if getattr(web_config.fetch, attr) != value:
            setattr(web_config.fetch, attr, value)
            changed = True

    if search_config.provider != provider_name:
        search_config.provider = provider_name
        changed = True

    credential = provider_option["credential"]
    if credential == "none":
        set_search_value("api_key", "")
        set_search_value("base_url", "")
    elif credential == "base_url":
        base_url = query_first_alias(query, "base_url", "baseUrl")
        base_url = base_url.strip() if base_url is not None else None
        if not base_url and previous_provider == provider_name and search_config.base_url:
            base_url = search_config.base_url
        if not base_url:
            raise WebUISettingsError("base_url is required")
        set_search_value("base_url", base_url)
        set_search_value("api_key", "")
    elif credential in {"api_key", "optional_api_key"}:
        raw_api_key = query_first_alias(query, "api_key", "apiKey")
        api_key = raw_api_key.strip() if raw_api_key is not None else None
        if api_key is None and previous_provider == provider_name and search_config.api_key:
            api_key = search_config.api_key
        if credential == "api_key" and not api_key:
            raise WebUISettingsError("api_key is required")
        set_search_value("api_key", api_key or "")
        set_search_value("base_url", "")
    else:
        raise WebUISettingsError("unknown web search credential type")

    max_results = query_first_alias(query, "max_results", "maxResults")
    if max_results is not None:
        try:
            parsed = int(max_results)
        except ValueError:
            raise WebUISettingsError("max_results must be an integer") from None
        if parsed < 1 or parsed > 10:
            raise WebUISettingsError("max_results must be between 1 and 10")
        set_search_value("max_results", parsed)

    timeout = query_first(query, "timeout")
    if timeout is not None:
        try:
            parsed_timeout = int(timeout)
        except ValueError:
            raise WebUISettingsError("timeout must be an integer") from None
        if parsed_timeout < 1 or parsed_timeout > 120:
            raise WebUISettingsError("timeout must be between 1 and 120")
        set_search_value("timeout", parsed_timeout)

    use_jina_reader = query_first_alias(query, "use_jina_reader", "useJinaReader")
    if use_jina_reader is not None:
        previous_jina_reader = web_config.fetch.use_jina_reader
        set_fetch_value("use_jina_reader", parse_bool(use_jina_reader, "use_jina_reader"))
        if web_config.fetch.use_jina_reader != previous_jina_reader:
            restart_required = True

    fetch_provider = query_first_alias(query, "fetch_provider", "fetchProvider")
    if fetch_provider is not None:
        normalized = fetch_provider.strip().lower()
        if normalized not in _WEB_FETCH_PROVIDERS:
            raise WebUISettingsError("fetch_provider must be auto, tinyfish, jina, or local")
        previous_fetch_provider = web_config.fetch.provider
        set_fetch_value("provider", normalized)
        if web_config.fetch.provider != previous_fetch_provider:
            restart_required = True

    browser = config.tools.agent_browser
    cdp_url = query_first_alias(query, "browser_cdp_url", "browserCdpUrl")
    if cdp_url is not None:
        value = cdp_url.strip()
        if value and not value.startswith(("http://", "https://")):
            raise WebUISettingsError("browser_cdp_url must start with http:// or https://")
        if browser.cdp_url != value:
            browser.cdp_url = value.rstrip("/")
            changed = True
            restart_required = True

    target = query_first_alias(query, "browser_target", "browserTarget")
    if target is not None:
        value = target.strip().lower()
        if value not in {"auto", "desktop", "external", "isolated"}:
            raise WebUISettingsError("browser_target must be auto, desktop, external, or isolated")
        if browser.target != value:
            browser.target = cast(Literal["auto", "desktop", "external", "isolated"], value)
            changed = True
            restart_required = True

    pin_tab = query_first_alias(query, "browser_pin_tab", "browserPinTab")
    if pin_tab is not None:
        value = parse_bool(pin_tab, "browser_pin_tab")
        if browser.pin_tab != value:
            browser.pin_tab = value
            changed = True
            restart_required = True

    session = query_first_alias(query, "browser_session", "browserSession")
    if session is not None:
        value = session.strip() or "default"
        if browser.session != value:
            browser.session = value
            changed = True
            restart_required = True

    launch_command = query_first_alias(query, "browser_launch_command", "browserLaunchCommand")
    if launch_command is not None:
        value = launch_command.strip()
        if browser.launch_command != value:
            browser.launch_command = value
            changed = True
            restart_required = True

    launch_wait = query_first_alias(query, "browser_launch_wait_seconds", "browserLaunchWaitSeconds")
    if launch_wait is not None:
        try:
            parsed_wait = int(launch_wait)
        except ValueError:
            raise WebUISettingsError("browser_launch_wait_seconds must be an integer") from None
        if parsed_wait < 1 or parsed_wait > 120:
            raise WebUISettingsError("browser_launch_wait_seconds must be between 1 and 120")
        if browser.launch_wait_seconds != parsed_wait:
            browser.launch_wait_seconds = parsed_wait
            changed = True
            restart_required = True

    return changed, restart_required


def update_api_settings(config: Config, query: QueryParams) -> None:
    """Update the managed OpenAI-compatible API configuration."""
    api = config.api
    host = query_first(query, "host")
    if host is not None:
        host = host.strip()
        if not host:
            raise WebUISettingsError("host is required")
        api.host = host

    port = query_first(query, "port")
    if port is not None:
        try:
            parsed_port = int(port)
        except ValueError:
            raise WebUISettingsError("port must be an integer") from None
        if parsed_port < 1 or parsed_port > 65535:
            raise WebUISettingsError("port must be between 1 and 65535")
        api.port = parsed_port

    timeout = query_first(query, "timeout")
    if timeout is not None:
        try:
            parsed_timeout = float(timeout)
        except ValueError:
            raise WebUISettingsError("timeout must be a number") from None
        if parsed_timeout < 1 or parsed_timeout > 3600:
            raise WebUISettingsError("timeout must be between 1 and 3600")
        api.timeout = parsed_timeout

    api_key = query_first_alias(query, "api_key", "apiKey")
    if api_key is not None:
        api.api_key = api_key.strip()
    if not is_loopback_host(api.host) and not api.api_key.strip():
        raise WebUISettingsError(
            "an API key is required when the API is available on the network"
        )


def update_image_generation_settings(
    config: Config,
    query: QueryParams,
    *,
    oauth_status: OAuthStatusReader,
) -> bool:
    image_config = config.tools.image_generation
    changed = False

    provider_name = query_first(query, "provider")
    if provider_name is not None:
        provider_name = provider_name.strip().lower()
        if not provider_name:
            raise WebUISettingsError("image generation provider is required")
        if get_image_gen_provider(provider_name) is None:
            raise WebUISettingsError("unknown image generation provider")
        if image_config.provider != provider_name:
            image_config.provider = provider_name
            changed = True

    enabled = query_first(query, "enabled")
    if enabled is not None:
        parsed_enabled = parse_bool(enabled, "enabled")
        if image_config.enabled != parsed_enabled:
            image_config.enabled = parsed_enabled
            changed = True

    model = query_first(query, "model")
    if model is not None:
        model = model.strip()
        if not model:
            raise WebUISettingsError("image generation model is required")
        if len(model) > 200:
            raise WebUISettingsError("image generation model is too long")
        if image_config.model != model:
            image_config.model = model
            changed = True

    default_aspect_ratio = query_first_alias(
        query,
        "default_aspect_ratio",
        "defaultAspectRatio",
    )
    if default_aspect_ratio is not None:
        default_aspect_ratio = default_aspect_ratio.strip()
        if default_aspect_ratio not in _IMAGE_GENERATION_ASPECT_RATIOS:
            raise WebUISettingsError("unsupported image generation aspect ratio")
        if image_config.default_aspect_ratio != default_aspect_ratio:
            image_config.default_aspect_ratio = default_aspect_ratio
            changed = True

    default_image_size = query_first_alias(
        query,
        "default_image_size",
        "defaultImageSize",
    )
    if default_image_size is not None:
        default_image_size = default_image_size.strip()
        if not default_image_size:
            raise WebUISettingsError("default image size is required")
        if len(default_image_size) > 32 or not all(
            char.isascii() and (char.isalnum() or char in {"x", "X", ":", "-", "_"})
            for char in default_image_size
        ):
            raise WebUISettingsError("unsupported image generation size")
        if image_config.default_image_size != default_image_size:
            image_config.default_image_size = default_image_size
            changed = True

    max_images_per_turn = query_first_alias(
        query,
        "max_images_per_turn",
        "maxImagesPerTurn",
    )
    if max_images_per_turn is not None:
        try:
            parsed_max = int(max_images_per_turn)
        except ValueError:
            raise WebUISettingsError("max_images_per_turn must be an integer") from None
        if parsed_max < 1 or parsed_max > 8:
            raise WebUISettingsError("max_images_per_turn must be between 1 and 8")
        if image_config.max_images_per_turn != parsed_max:
            image_config.max_images_per_turn = parsed_max
            changed = True

    if image_config.enabled:
        selected_provider = next(
            (
                provider
                for provider in _image_generation_provider_rows(
                    config,
                    oauth_status=oauth_status,
                )
                if provider["name"] == image_config.provider
            ),
            None,
        )
        if not selected_provider or not selected_provider["configured"]:
            raise WebUISettingsError("image generation provider is not configured")
    if any(value is not None for value in (provider_name, enabled, model, default_aspect_ratio,
                                           default_image_size, max_images_per_turn)):
        if image_config.configuration_source != "upstream":
            image_config.configuration_source = "upstream"
            changed = True
    return changed


def update_transcription_settings(config: Config, query: QueryParams) -> bool:
    transcription = config.transcription
    changed = False

    enabled = query_first(query, "enabled")
    if enabled is not None:
        parsed_enabled = parse_bool(enabled, "enabled")
        if transcription.enabled != parsed_enabled:
            transcription.enabled = parsed_enabled
            changed = True

    provider = query_first(query, "provider")
    if provider is not None:
        provider = provider.strip().lower()
        provider_spec = resolve_transcription_provider(provider)
        if provider_spec is None:
            raise WebUISettingsError("unknown transcription provider")
        provider = provider_spec.name
        if transcription.provider != provider:
            transcription.provider = provider
            changed = True

    model = query_first(query, "model")
    if model is not None:
        model = model.strip() or None
        if model is not None and len(model) > 200:
            raise WebUISettingsError("transcription model is too long")
        if transcription.model != model:
            transcription.model = model
            changed = True

    language = query_first(query, "language")
    if language is not None:
        language = language.strip().lower() or None
        if language is not None and not re.fullmatch(r"[a-z]{2,3}", language):
            raise WebUISettingsError(
                "transcription language must be 2-3 lowercase letters"
            )
        if transcription.language != language:
            transcription.language = language
            changed = True

    max_duration_sec = query_first_alias(query, "max_duration_sec", "maxDurationSec")
    if max_duration_sec is not None:
        try:
            parsed_duration = int(max_duration_sec)
        except ValueError:
            raise WebUISettingsError("max_duration_sec must be an integer") from None
        if parsed_duration < 1 or parsed_duration > 600:
            raise WebUISettingsError("max_duration_sec must be between 1 and 600")
        if transcription.max_duration_sec != parsed_duration:
            transcription.max_duration_sec = parsed_duration
            changed = True

    max_upload_mb = query_first_alias(query, "max_upload_mb", "maxUploadMb")
    if max_upload_mb is not None:
        try:
            parsed_upload = int(max_upload_mb)
        except ValueError:
            raise WebUISettingsError("max_upload_mb must be an integer") from None
        if parsed_upload < 1 or parsed_upload > 100:
            raise WebUISettingsError("max_upload_mb must be between 1 and 100")
        if transcription.max_upload_mb != parsed_upload:
            transcription.max_upload_mb = parsed_upload
            changed = True

    correct_text = query_first_alias(query, "correct_text", "correctText")
    if correct_text is not None:
        parsed_correct = parse_bool(correct_text, "correct_text")
        if transcription.correct_text != parsed_correct:
            transcription.correct_text = parsed_correct
            changed = True

    if _update_local_transcription_settings(config, query):
        changed = True

    spec = resolve_transcription_provider(transcription.provider)
    if (
        spec is not None
        and spec.local
        and transcription.model is not None
        and transcription.model not in LOCAL_MODEL_IDS
    ):
        if model is not None:
            raise WebUISettingsError("unknown local transcription model")
        # Switching to the local engine drops a model saved for a cloud provider.
        transcription.model = None
        changed = True
    return changed


def _update_local_transcription_settings(config: Config, query: QueryParams) -> bool:
    local = config.transcription.local
    changed = False

    device = query_first_alias(query, "local_device", "localDevice")
    if device is not None:
        parsed_device = normalize_device(device)
        if parsed_device is None:
            raise WebUISettingsError("local device must be cpu, mps or cuda:N")
        if local.device != parsed_device:
            local.device = parsed_device
            changed = True

    threads = query_first_alias(query, "local_threads", "localThreads")
    if threads is not None:
        parsed_threads: int | None
        if not threads.strip():
            parsed_threads = None
        else:
            try:
                parsed_threads = int(threads)
            except ValueError:
                raise WebUISettingsError("local threads must be an integer") from None
            if parsed_threads < 1 or parsed_threads > 256:
                raise WebUISettingsError("local threads must be between 1 and 256")
        if local.threads != parsed_threads:
            local.threads = parsed_threads
            changed = True

    idle = query_first_alias(query, "local_idle_unload_minutes", "localIdleUnloadMinutes")
    if idle is not None:
        try:
            parsed_idle = int(idle)
        except ValueError:
            raise WebUISettingsError("idle unload minutes must be an integer") from None
        if parsed_idle < 0 or parsed_idle > 1440:
            raise WebUISettingsError("idle unload minutes must be between 0 and 1440")
        if local.idle_unload_minutes != parsed_idle:
            local.idle_unload_minutes = parsed_idle
            changed = True
    return changed


def network_safety_payload(config: Config) -> dict[str, Any]:
    """Return the network-related fields embedded in the advanced DTO."""
    return {
        "webui_allow_local_service_access": config.tools.webui_allow_local_service_access,
        "allow_local_preview_access": config.tools.webui_allow_local_service_access,
        "webui_default_access_mode": read_webui_default_access_mode(),
        "sandbox_auto_review": config.tools.permissions.sandbox_auto_review,
        "private_service_protection_enabled": True,
        "ssrf_whitelist_count": len(config.tools.ssrf_whitelist),
    }


def masked_api_secret(value: str) -> str | None:
    value = value.strip()
    if not value:
        return None
    return f"{value[:3]}...{value[-4:]}" if len(value) > 8 else "configured"


def api_runtime_message(message: str) -> str:
    known = {
        "api_exited_during_startup": "API server exited during startup. Check its log for details.",
        "api_stop_timeout": "API server did not stop in time.",
        "api_state_stale": "API server state was stale; try starting it again.",
    }
    if message in known:
        return known[message]
    if message.startswith("api_"):
        return f"API server {message.removeprefix('api_').replace('_', ' ')}"
    return message.replace("_", " ")


def api_service_payload(
    settings: WebUISettingsServices,
    runtime: ApiRuntime,
    *,
    last_action: str | None = None,
) -> dict[str, Any]:
    config = settings.config.load()
    status = runtime.status()
    extras = optional_dependency_groups()
    connect_host = (
        "127.0.0.1" if config.api.host in {"0.0.0.0", "::"} else config.api.host
    )
    payload = {
        "installed": extra_installed("api", extras.get("api")),
        "running": status.running,
        "managed": status.running,
        "host": config.api.host,
        "port": config.api.port,
        "timeout": config.api.timeout,
        "api_key_hint": masked_api_secret(config.api.api_key),
        "endpoint": f"http://{connect_host}:{config.api.port}/v1",
        "command": "kohaku serve",
        "log_path": str(status.log_path),
    }
    if last_action:
        payload["last_action"] = last_action
    return payload


class CapabilitySettingsHandler:
    """Handle capability commands after transport authentication and decoding."""

    def __init__(self, settings: WebUISettingsServices, logger: Any) -> None:
        self.settings = settings
        self.logger = logger

    async def handle(
        self,
        action: str,
        request: SettingsRequest,
        operations: CapabilitySettingsOperations,
    ) -> SettingsRouteResult:
        if action == "api-status":
            return SettingsRouteResult.success(
                api_service_payload(self.settings, operations.api_runtime())
            )
        if action == "api-start":
            return await self._start_api(request, operations)
        if action == "api-stop":
            return await self._stop_api(operations)
        if action == "transcription-local-status":
            refresh = query_first(request.query, "refresh") in {"1", "true"}
            return SettingsRouteResult.success(
                await local_transcription_status_payload(
                    self.settings.config.load(),
                    refresh=refresh,
                )
            )
        if action == "transcription-local-install":
            return self._install_local_transcription()

        mutation = {
            "web-search-update": (
                operations.update_web_search,
                "browser",
                False,
            ),
            "transcription-update": (
                operations.update_transcription,
                None,
                False,
            ),
            "network-update": (
                operations.update_network,
                "runtime",
                False,
            ),
            "image-update": (
                operations.update_image,
                "image",
                True,
            ),
        }.get(action)
        if mutation is None:
            return SettingsRouteResult.failure(404, "unknown settings action")

        operation, section, apply_image_reload = mutation
        try:
            payload = self.settings.mutate(operation, request.query)
        except WebUISettingsError as exc:
            return SettingsRouteResult.failure(exc.status, exc.message)
        if apply_image_reload:
            payload, image_restart_cleared = await self.apply_image_runtime_change(
                payload,
                operations.reload_image,
            )
        else:
            image_restart_cleared = False
        return SettingsRouteResult.success(
            payload,
            decorate_restart=True,
            restart_section=section,
            clear_restart_section=("image" if image_restart_cleared else None),
        )

    def _install_local_transcription(self) -> SettingsRouteResult:
        config = self.settings.config.load()
        model = resolve_transcription_config(config).model
        if model not in LOCAL_MODEL_IDS:
            model = LOCAL_MODELS[0].id
        installer = get_local_installer()
        if not installer.installing:
            installer.start(model)
            if installer.error == "python_override":
                return SettingsRouteResult.failure(
                    409,
                    "local engine runtime is provided by KOHAKU_LOCAL_STT_PYTHON",
                )
        return SettingsRouteResult.success({"runtime": dict(local_runtime_status())})

    async def apply_image_runtime_change(
        self,
        payload: dict[str, Any],
        reload_image: Callable[[], Awaitable[dict[str, Any]]],
    ) -> tuple[dict[str, Any], bool]:
        """Hot-apply image settings, preserving restart fallback on failure."""
        if not payload.get("requires_restart"):
            return payload, False
        try:
            result = await reload_image()
        except Exception:
            self.logger.exception("failed to hot-reload image generation settings")
            return payload, False

        applied = bool(result.get("ok")) and not result.get("requires_restart")
        updated = dict(payload)
        updated["requires_restart"] = not applied
        if not applied:
            self.logger.warning(
                "image generation settings were saved but require restart: {}",
                result.get("message") or "hot reload failed",
            )
        return updated, applied

    async def _start_api(
        self,
        request: SettingsRequest,
        operations: CapabilitySettingsOperations,
    ) -> SettingsRouteResult:
        api_key = (request.payload or {}).get("api_key")
        if api_key is not None and not isinstance(api_key, str):
            return SettingsRouteResult.failure(
                400,
                "API service API key must be a string",
            )
        try:
            await asyncio.to_thread(
                self.settings.mutate,
                operations.nanobot_features_action,
                "enable",
                {"name": ["api"]},
                allow_install=self._allow_feature_package_install(request),
            )
            self.settings.mutate(operations.update_api, request.query)
            config = self.settings.config.load()
            runtime = operations.api_runtime()
            options = ApiStartOptions(
                host=config.api.host,
                port=config.api.port,
                workspace=str(config.workspace_path),
                config_path=str(self.settings.config.path),
            )
            current = runtime.status()
            result = await asyncio.to_thread(
                runtime.restart if current.running else runtime.start_background,
                options,
            )
            if not result.ok:
                return SettingsRouteResult.failure(
                    500,
                    api_runtime_message(result.message),
                )
        except (WebUISettingsError, OptionalFeatureError) as exc:
            return SettingsRouteResult.failure(
                getattr(exc, "status", 400),
                getattr(exc, "message", str(exc)),
            )
        except Exception as exc:
            self.logger.exception("failed to start managed API service")
            return SettingsRouteResult.failure(500, str(exc))
        return SettingsRouteResult.success(
            api_service_payload(
                self.settings,
                operations.api_runtime(),
                last_action="started",
            )
        )

    async def _stop_api(
        self,
        operations: CapabilitySettingsOperations,
    ) -> SettingsRouteResult:
        runtime = operations.api_runtime()
        try:
            result = await asyncio.to_thread(runtime.stop)
        except Exception as exc:
            self.logger.exception("failed to stop managed API service")
            return SettingsRouteResult.failure(500, str(exc))
        if not result.ok and result.message != "api_not_running":
            return SettingsRouteResult.failure(
                500,
                api_runtime_message(result.message),
            )
        return SettingsRouteResult.success(
            api_service_payload(
                self.settings,
                operations.api_runtime(),
                last_action="stopped",
            )
        )

    def _allow_feature_package_install(self, request: SettingsRequest) -> bool:
        if request.local_browser:
            return True
        try:
            return bool(
                self.settings.config.load().tools.webui_allow_remote_package_install
            )
        except Exception:
            self.logger.exception("failed to load remote package install policy")
            return False
