"""Discover and normalize the model catalog for a configured provider."""

from __future__ import annotations

import math
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from typing import Literal, NotRequired, TypedDict, cast

import httpx

from kohaku.config.loader import resolve_env_refs
from kohaku.config.schema import ProviderConfig
from kohaku.providers.factory import provider_extra_headers
from kohaku.providers.oauth_credentials import CredentialOwner
from kohaku.providers.oauth_model_catalog import CatalogSource, get_oauth_model_catalog
from kohaku.providers.registry import ProviderSpec

HttpGet = Callable[..., httpx.Response]

_DEFAULT_API_BASES = {
    "anthropic": "https://api.anthropic.com/v1",
    "openai": "https://api.openai.com/v1",
}
_ENV_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_DISCOVERED_REASONING_EFFORTS_MAX = 512
_DISCOVERED_REASONING_EFFORTS_LOCK = threading.Lock()
_DISCOVERED_REASONING_EFFORTS: dict[tuple[str, str], tuple[str, ...]] = {}


def _extract_reasoning_efforts(row_mapping: dict[object, object]) -> list[str]:
    """Extract normalized reasoning effort levels from common model catalog schemas."""
    raw: object = row_mapping.get("reasoning_efforts")
    if not isinstance(raw, list):
        raw = row_mapping.get("supported_reasoning_levels")
    if not isinstance(raw, list):
        capabilities = row_mapping.get("capabilities")
        if isinstance(capabilities, dict):
            supports = cast(dict[object, object], capabilities).get("supports")
            if isinstance(supports, dict):
                raw = cast(dict[object, object], supports).get("reasoning_effort")
    if not isinstance(raw, list):
        return []
    efforts: list[str] = []
    for item in cast(list[object], raw):
        if isinstance(item, str):
            effort = item.strip()
        elif isinstance(item, dict):
            mapping = cast(dict[object, object], item)
            effort = ""
            for key in ("effort", "value", "id"):
                val = mapping.get(key)
                if isinstance(val, str) and val.strip():
                    effort = val.strip()
                    break
        else:
            effort = ""
        if effort and effort not in efforts:
            efforts.append(effort)
    return efforts


def record_discovered_reasoning_efforts(
    provider_name: str,
    models: Sequence[DiscoveredModelPayload],
) -> None:
    """Update cached reasoning effort lists for each model in the provider's response."""
    provider_key = provider_name.strip().lower()
    if not provider_key:
        return
    updates: list[tuple[tuple[str, str], tuple[str, ...] | None]] = []
    for row in models:
        efforts = row.get("reasoning_efforts", [])
        cleaned = tuple(dict.fromkeys(e.strip() for e in efforts if e.strip()))
        model_id = row["id"].strip().lower()
        slug = model_id.rsplit("/", 1)[-1]
        # An empty tuple means runtime-managed effort. None means no catalog evidence.
        declared = provider_key == "local_manager" and "reasoning_efforts" in row
        value = cleaned if cleaned or declared else None
        updates.append(((provider_key, model_id), value))
        if slug != model_id:
            updates.append(((provider_key, slug), value))
    if not updates:
        return
    with _DISCOVERED_REASONING_EFFORTS_LOCK:
        for key, value in updates:
            _DISCOVERED_REASONING_EFFORTS.pop(key, None)
            if value is not None:
                _DISCOVERED_REASONING_EFFORTS[key] = value
        while len(_DISCOVERED_REASONING_EFFORTS) > _DISCOVERED_REASONING_EFFORTS_MAX:
            oldest = next(iter(_DISCOVERED_REASONING_EFFORTS))
            _DISCOVERED_REASONING_EFFORTS.pop(oldest, None)


def peek_discovered_reasoning_efforts(
    provider_name: str,
    model: str,
) -> tuple[str, ...] | None:
    """Return cached reasoning effort levels for a previously discovered model."""
    provider_key = provider_name.strip().lower()
    model_lower = model.strip().lower()
    if not provider_key or not model_lower:
        return None
    slug = model_lower.rsplit("/", 1)[-1]
    with _DISCOVERED_REASONING_EFFORTS_LOCK:
        return _DISCOVERED_REASONING_EFFORTS.get(
            (provider_key, model_lower), _DISCOVERED_REASONING_EFFORTS.get((provider_key, slug))
        )


def clear_discovered_reasoning_efforts() -> None:
    """Clear the in-memory discovered reasoning effort cache (primarily for tests)."""
    with _DISCOVERED_REASONING_EFFORTS_LOCK:
        _DISCOVERED_REASONING_EFFORTS.clear()


class DiscoveredModelPayload(TypedDict):
    id: str
    label: str | None
    owned_by: str | None
    context_window: int | None
    description: NotRequired[str | None]
    reasoning_efforts: NotRequired[list[str]]
    default_reasoning_effort: NotRequired[str]
    supports_backend_search: NotRequired[bool]


class ProviderModelCatalogPayload(TypedDict):
    provider: str
    label: str
    catalog_kind: str
    status: Literal["available", "unsupported", "not_configured", "missing_api_base", "error"]
    models: list[DiscoveredModelPayload]
    model_count: int
    message: str | None
    fetched_at: float
    source: NotRequired[CatalogSource]


def _resolve_env_placeholders(value: str | None) -> str | None:
    if not value:
        return None
    missing = False

    def replace(match: re.Match[str]) -> str:
        nonlocal missing
        env_value = os.environ.get(match.group(1))
        if env_value is None:
            missing = True
            return ""
        return env_value

    resolved = _ENV_REF_RE.sub(replace, value).strip()
    if missing and not resolved:
        return None
    return resolved or None


def provider_requires_api_key(spec: ProviderSpec) -> bool:
    if spec.name == "azure_openai":
        return False
    if spec.is_oauth:
        return False
    if spec.is_local or spec.is_direct:
        return False
    return True


def model_catalog_kind(spec: ProviderSpec) -> str:
    catalog = spec.model_catalog
    if catalog != "auto":
        return catalog
    if spec.is_transcription_only or spec.is_oauth:
        return "unsupported"
    if spec.backend == "anthropic":
        return "official"
    if spec.backend != "openai_compat":
        return "unsupported"
    if spec.is_local:
        return "local"
    if spec.is_direct:
        return "custom"
    if spec.is_gateway:
        return "catalog"
    return "official"


def _model_id_from_row(row: dict[object, object]) -> str | None:
    for key in ("id", "name", "model"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _model_context_window(row: dict[object, object]) -> int | None:
    for key in (
        "context_window",
        "context_length",
        "max_context_length",
        "max_model_len",
        "max_input_tokens",
    ):
        value = row.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
        if isinstance(value, float) and math.isfinite(value) and value >= 1:
            return int(value)
    return None


def _model_row_payload(row: object) -> DiscoveredModelPayload | None:
    if isinstance(row, str) and row.strip():
        return {"id": row.strip(), "label": None, "owned_by": None, "context_window": None}
    if not isinstance(row, dict):
        return None
    row_mapping = cast(dict[object, object], row)
    if row_mapping.get("is_default_profile") is False:
        return None
    model_id = _model_id_from_row(row_mapping)
    if not model_id:
        return None

    raw_label = row_mapping.get("display_name") or row_mapping.get("label") or row_mapping.get("name")
    label = raw_label.strip() if isinstance(raw_label, str) else ""
    raw_owner = row_mapping.get("owned_by") or row_mapping.get("owner") or row_mapping.get("organization")
    payload: DiscoveredModelPayload = {
        "id": model_id,
        "label": label or None,
        "owned_by": (raw_owner.strip() or None) if isinstance(raw_owner, str) else None,
        "context_window": _model_context_window(row_mapping),
    }
    description = row_mapping.get("description")
    if isinstance(description, str) and description.strip():
        payload["description"] = description.strip()
    reasoning_efforts = _extract_reasoning_efforts(row_mapping)
    if reasoning_efforts:
        payload["reasoning_efforts"] = reasoning_efforts
        raw_default = row_mapping.get("default_reasoning_effort")
        if isinstance(raw_default, str) and raw_default in reasoning_efforts:
            payload["default_reasoning_effort"] = raw_default
    supports_search = row_mapping.get("supports_backend_search")
    if isinstance(supports_search, bool):
        payload["supports_backend_search"] = supports_search
    return payload


def _extract_model_rows(body: object, *, local_manager: bool = False) -> list[DiscoveredModelPayload]:
    raw_rows = cast(dict[object, object], body).get("data") if isinstance(body, dict) else body
    if not isinstance(raw_rows, list):
        return []
    rows: list[DiscoveredModelPayload] = []
    seen: set[str] = set()
    for raw_row in cast(list[object], raw_rows):
        row = _model_row_payload(raw_row)
        if row is None or row["id"] in seen:
            continue
        # Manager serving metadata describes a runtime. A budget or launch default
        # alone does not declare any selectable per-request effort levels.
        if local_manager and isinstance(raw_row, dict) and isinstance(
            cast(dict[object, object], raw_row).get("serving"), dict
        ):
            row.setdefault("reasoning_efforts", [])
        seen.add(row["id"])
        rows.append(row)
    return rows


def discover_provider_models(
    spec: ProviderSpec,
    provider_config: ProviderConfig,
    *,
    provider_key: str | None = None,
    http_get: HttpGet = httpx.get,
    credential_owner: CredentialOwner | None = None,
    timeout: float = 10.0,
) -> ProviderModelCatalogPayload:
    """Fetch an advisory model list for one provider."""
    catalog_kind = model_catalog_kind(spec)
    base_payload: ProviderModelCatalogPayload = {
        "provider": provider_key or spec.name,
        "label": provider_config.display_name or spec.label,
        "catalog_kind": catalog_kind,
        "status": "available",
        "models": [],
        "model_count": 0,
        "message": None,
        "fetched_at": time.time(),
    }
    if catalog_kind == "unsupported":
        return {
            **base_payload,
            "status": "unsupported",
            "message": "Model list is not available for this provider. Type a model ID manually.",
        }
    if catalog_kind == "builtin":
        rows: list[DiscoveredModelPayload] = []
        for model in spec.builtin_models:
            builtin_row: DiscoveredModelPayload = {
                "id": model.id,
                "label": model.label or None,
                "description": model.description or None,
                "owned_by": spec.label,
                "context_window": model.context_window,
            }
            if model.reasoning_efforts:
                builtin_row["reasoning_efforts"] = list(model.reasoning_efforts)
            rows.append(builtin_row)
        return {
            **base_payload,
            "models": rows,
            "model_count": len(rows),
        }
    if catalog_kind == "hybrid":
        proxy = _resolve_env_placeholders(provider_config.proxy)
        catalog = get_oauth_model_catalog(spec.name, proxy=proxy, owner=credential_owner)
        oauth_rows: list[DiscoveredModelPayload] = [
            {
                "id": model.id,
                "label": model.label or None,
                "description": model.description or None,
                "owned_by": model.owned_by or spec.label,
                "context_window": model.context_window,
                "reasoning_efforts": list(model.reasoning_efforts),
                "supports_backend_search": model.supports_backend_search,
            }
            for model in catalog.models
        ]
        return {
            **base_payload,
            "source": catalog.source,
            "models": oauth_rows,
            "model_count": len(oauth_rows),
            "message": catalog.message,
            "fetched_at": catalog.fetched_at,
        }

    if provider_config.api_base:
        # Never send credentials for an explicitly configured endpoint to a
        # different origin if the endpoint's environment reference is unset.
        api_base = resolve_env_refs(provider_config.api_base).strip()
    else:
        api_base = spec.default_api_base or _DEFAULT_API_BASES.get(spec.name, "")
    if not api_base:
        return {
            **base_payload,
            "status": "missing_api_base",
            "message": "Configure an API base URL to load models.",
        }

    api_key = _resolve_env_placeholders(provider_config.api_key)
    if provider_requires_api_key(spec) and not api_key:
        return {
            **base_payload,
            "status": "not_configured",
            "message": "Configure this provider before loading models.",
        }

    headers = {"Accept": "application/json"}
    if spec.backend == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
        if api_key:
            headers["X-Api-Key"] = api_key
    elif api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    extra_headers: dict[str, str] = {}
    for name, value in (provider_extra_headers(spec, provider_config) or {}).items():
        resolved = resolve_env_refs(value)
        if value and not resolved:
            return {
                **base_payload,
                "status": "not_configured",
                "message": "A configured provider header is missing from the environment.",
            }
        extra_headers[name] = resolved

    api_base = api_base.rstrip("/")
    if spec.backend == "anthropic" and not api_base.endswith("/v1"):
        api_base += "/v1"
    models_url = f"{api_base}/models"

    try:
        request_headers = httpx.Headers(headers)
        request_headers.update(extra_headers)
        response = http_get(
            models_url,
            headers=request_headers,
            timeout=timeout,
            follow_redirects=False,
        )
        response.raise_for_status()
        models = _extract_model_rows(response.json(), local_manager=spec.name == "local_manager")
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in {401, 403}:
            return {
                **base_payload,
                "status": "not_configured",
                "message": "The provider rejected the configured credential.",
            }
        return {
            **base_payload,
            "status": "error",
            "message": f"Model list request failed with HTTP {status}.",
        }
    except (httpx.HTTPError, ValueError):
        return {
            **base_payload,
            "status": "error",
            "message": "Could not load models from the configured provider.",
        }

    record_discovered_reasoning_efforts(provider_key or spec.name, models)
    if provider_key and provider_key != spec.name:
        record_discovered_reasoning_efforts(spec.name, models)
    return {
        **base_payload,
        "models": models,
        "model_count": len(models),
    }
