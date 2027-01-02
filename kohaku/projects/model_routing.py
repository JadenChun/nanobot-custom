"""Model routing configuration resolution, locality disclosure, and lifetime helpers."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from kohaku.config.schema import (
    Config,
    RoleModelDefaultConfig,
    SuperAgentModelRoutingConfig,
)
from kohaku.projects.projection import ModelLocality, resolve_model_locality_from_config
from kohaku.providers.registry import reasoning_effort_values_for
from kohaku.session.next_turn_preferences import (
    NextTurnPreferences,
    read_preferences,
    update_preferences,
)

if TYPE_CHECKING:
    from kohaku.session.manager import JsonlSessionStore

STANDARD_ROUTING_ROLES: tuple[str, ...] = (
    "planning",
    "coding",
    "explore",
    "review",
    "research",
    "writing",
    "utility",
)
FOREGROUND_ROLE_ROUTING_MAP: dict[str, tuple[str, ...]] = {
    "planner": ("planning",),
    "worker": ("coding",),
    "reviewer": ("review",),
    "explorer": ("explore", "research"),
}
ROLE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")

ChoiceLifetime = Literal["this_action", "session_default", "role_default"]

_DEFAULT_ROLE_DESCRIPTIONS: dict[str, str] = {
    "planning": "Architecture and multi-step planning",
    "coding": "Implementation and debugging",
    "explore": "Read-only codebase/document scanning and summarization",
    "review": "Independent read-only audit and verification",
    "research": "Comparison and document review",
    "writing": "Drafting and editing",
    "utility": "Lightweight background chores (titles, triage, short summaries)",
}


def resolve_foreground_role_default(
    routing: SuperAgentModelRoutingConfig,
    role: str,
) -> tuple[str | None, str | None]:
    """Return ``(preset_or_None, reasoning_effort_or_None)`` for a foreground delegation role.

    When a role maps to multiple candidate routing keys (for example ``explorer`` ->
    ``("explore", "research")``), the first configured non-default entry wins.
    A preset of ``"default"`` returns ``None`` so the caller stays on its parent runtime.
    """
    candidates = FOREGROUND_ROLE_ROUTING_MAP.get(role, (role,))
    for candidate_role in candidates:
        role_cfg = routing.role_defaults.get(candidate_role)
        if role_cfg is None:
            continue
        preset = role_cfg.preset.strip()
        effort = role_cfg.reasoning_effort
        if preset != "default" or effort is not None:
            return (preset if preset != "default" else None, effort)
    return None, None


class ModelRoutingError(ValueError):
    """Structured error raised for invalid model routing configuration or requests."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


class ResolvedPresetSpec(BaseModel):
    """Resolved preset metadata computed from actual configured provider/endpoint."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    model: str
    provider: str
    api_base: str | None = None
    locality: ModelLocality
    supported_reasoning_efforts: list[str] = Field(default_factory=list)
    default_reasoning_effort: str | None = None
    config_fingerprint: str


class ResolvedModelChoice(BaseModel):
    """Resolved model routing choice for proposals, session defaults, or Settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    preset: str
    provider: str
    model: str
    locality: ModelLocality
    reasoning_effort: str | None = None
    config_fingerprint: str
    scope: ChoiceLifetime
    locality_disclosure: str
    matches_requested_locality: bool = True


class ModelRoutingRecheckResult(BaseModel):
    """Outcome of re-verifying a previously recorded model routing choice."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ok: bool
    needs_review: bool
    reasons: list[str] = Field(default_factory=list)
    current: ResolvedModelChoice | None = None
    detail: str


def format_locality_disclosure(
    locality: ModelLocality,
    provider: str,
    model: str,
) -> str:
    """Format an explicit user-facing locality disclosure before sharing context."""
    if locality == "local":
        return f"Context will be sent to Local ({provider} / {model})."
    if locality == "cloud":
        return f"Context will be sent to Cloud ({provider} / {model})."
    return f"Context destination locality is Unknown ({provider} / {model})."


def _compute_config_fingerprint(
    *,
    preset_name: str,
    provider: str,
    model: str,
    api_base: str | None,
    locality: ModelLocality,
    default_reasoning_effort: str | None,
    max_tokens: int | None,
    context_window_tokens: int,
    temperature: float,
) -> str:
    canonical = json.dumps(
        {
            "preset": preset_name,
            "provider": provider,
            "model": model,
            "api_base": api_base,
            "locality": locality,
            "default_reasoning_effort": default_reasoning_effort,
            "max_tokens": max_tokens,
            "context_window_tokens": context_window_tokens,
            "temperature": temperature,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def canonical_routing_preset_name(config: Config, preset_name: str) -> str:
    """Map the routing ``default`` alias to the primary preset selected in Settings.

    ``default`` in routing means "follow the primary model". The primary is
    ``agents.defaults.model_preset``; the legacy ``agents.defaults.model`` fields
    apply only when no named primary is set. Returning the concrete name keeps
    launched sessions on the same model the choice was resolved and checked against.
    """
    cleaned = preset_name.strip()
    if cleaned != "default":
        return cleaned
    primary = config.agents.defaults.model_preset
    if primary and primary != "default" and primary in config.model_presets:
        return primary
    return cleaned


def resolve_preset_spec(config: Config, preset_name: str) -> ResolvedPresetSpec:
    """Resolve ``preset_name`` against ``config`` without trusting display labels."""
    if not isinstance(cast(object, preset_name), str) or not preset_name.strip():
        raise ModelRoutingError("invalid_preset", "Model preset name must not be empty.")
    cleaned = canonical_routing_preset_name(config, preset_name)
    if cleaned == "default":
        preset = config.resolve_default_preset()
    elif cleaned in config.model_presets:
        preset = config.model_presets[cleaned]
    else:
        needle = cleaned.casefold()
        ci_exact = [k for k in config.model_presets if k.casefold() == needle]
        if len(ci_exact) == 1:
            cleaned = ci_exact[0]
            preset = config.model_presets[cleaned]
        else:
            fuzzy = [
                k
                for k, p in config.model_presets.items()
                if needle in k.casefold() or needle in (p.model or "").casefold()
            ]
            if len(fuzzy) == 1:
                cleaned = fuzzy[0]
                preset = config.model_presets[cleaned]
            else:
                available = ", ".join(sorted(config.model_presets)) or "default"
                raise ModelRoutingError(
                    "invalid_preset",
                    f"Unknown model preset: {cleaned!r}. Available presets: {available}.",
                )

    matched_provider = config.get_provider_name(preset.model, preset=preset)
    provider_label = matched_provider or (
        preset.provider if preset.provider != "auto" else "unknown"
    )
    api_base = config.get_api_base(preset.model, preset=preset)
    locality = resolve_model_locality_from_config(
        config,
        cleaned,
        has_verified_metadata=True,
    )
    supported_efforts = [
        level
        for level in reasoning_effort_values_for(matched_provider or "", preset.model)
        if level
    ]
    default_effort = (
        preset.reasoning_effort.strip()
        if isinstance(preset.reasoning_effort, str) and preset.reasoning_effort.strip()
        else None
    )
    fingerprint = _compute_config_fingerprint(
        preset_name=cleaned,
        provider=provider_label,
        model=preset.model,
        api_base=api_base,
        locality=locality,
        default_reasoning_effort=default_effort,
        max_tokens=preset.max_tokens,
        context_window_tokens=preset.context_window_tokens,
        temperature=preset.temperature,
    )
    return ResolvedPresetSpec(
        name=cleaned,
        model=preset.model,
        provider=provider_label,
        api_base=api_base,
        locality=locality,
        supported_reasoning_efforts=supported_efforts,
        default_reasoning_effort=default_effort,
        config_fingerprint=fingerprint,
    )


def validate_reasoning_effort(
    spec: ResolvedPresetSpec,
    reasoning_effort: str | None,
) -> str | None:
    """Validate an optional reasoning effort against ``spec``'s supported levels."""
    if reasoning_effort is None:
        return None
    if not isinstance(cast(object, reasoning_effort), str):
        raise ModelRoutingError(
            "invalid_reasoning_effort",
            "reasoning_effort must be a string or null.",
        )
    cleaned = reasoning_effort.strip()
    if not cleaned or cleaned.lower() == "default":
        return None
    if cleaned not in spec.supported_reasoning_efforts:
        supported_desc = ", ".join(spec.supported_reasoning_efforts) or "(none)"
        raise ModelRoutingError(
            "invalid_reasoning_effort",
            f"Reasoning effort {cleaned!r} is not supported for preset {spec.name!r} "
            f"({spec.model}). Supported values: {supported_desc}.",
        )
    return cleaned


def resolve_routing_choice(
    config: Config,
    *,
    preset_name: str | None = None,
    role: str | None = None,
    reasoning_effort: str | None = None,
    scope: ChoiceLifetime = "this_action",
    requested_locality: ModelLocality | None = None,
    mode: str | None = None,
    active_session_preset: str | None = None,
    active_session_model: str | None = None,
    active_session_reasoning_effort: str | None = None,
) -> ResolvedModelChoice:
    """Resolve a model routing choice, enforcing steering and locality rules."""
    if scope not in ("this_action", "session_default", "role_default"):
        raise ModelRoutingError("invalid_request", f"Invalid choice scope: {scope!r}")

    role_cfg: RoleModelDefaultConfig | None = None
    if role is not None:
        normalized_role = role.strip()
        if not normalized_role or ROLE_SLUG_RE.fullmatch(normalized_role) is None:
            raise ModelRoutingError("invalid_role", f"Invalid routing role: {role!r}")
        role_cfg = config.superagent.model_routing.role_defaults.get(normalized_role)

    explicit_preset = (
        preset_name.strip()
        if isinstance(preset_name, str) and preset_name.strip()
        else None
    )

    if mode == "steer_active":
        if explicit_preset is not None:
            expected_active = canonical_routing_preset_name(
                config, active_session_preset or "default"
            )
            if canonical_routing_preset_name(config, explicit_preset) != expected_active:
                raise ModelRoutingError(
                    "steering_model_change_disallowed",
                    "Steering an active run cannot change the running model; "
                    "queue a next turn or wait for turn completion.",
                )
        if reasoning_effort is not None:
            cleaned_req_effort = reasoning_effort.strip() or None
            if cleaned_req_effort != active_session_reasoning_effort:
                raise ModelRoutingError(
                    "steering_model_change_disallowed",
                    "Steering an active run cannot change reasoning effort mid-turn.",
                )

    if explicit_preset is not None:
        effective_preset = explicit_preset
    elif mode == "steer_active" and active_session_preset is not None:
        effective_preset = active_session_preset
    elif role_cfg is not None:
        effective_preset = role_cfg.preset
    elif role is None:
        effective_preset = config.superagent.model_routing.main_assistant
    else:
        effective_preset = "default"

    spec = resolve_preset_spec(config, effective_preset)

    if mode == "steer_active" and active_session_model is not None:
        if spec.model != active_session_model:
            raise ModelRoutingError(
                "steering_model_change_disallowed",
                "Steering an active run cannot switch to a different model.",
            )

    if reasoning_effort is not None:
        candidate_effort: str | None = reasoning_effort
    elif explicit_preset is None and role_cfg is not None:
        candidate_effort = role_cfg.reasoning_effort
    else:
        candidate_effort = spec.default_reasoning_effort

    validated_effort = validate_reasoning_effort(spec, candidate_effort)
    matches_requested_locality = (
        True if requested_locality is None else spec.locality == requested_locality
    )
    disclosure = format_locality_disclosure(spec.locality, spec.provider, spec.model)

    return ResolvedModelChoice(
        preset=spec.name,
        provider=spec.provider,
        model=spec.model,
        locality=spec.locality,
        reasoning_effort=validated_effort,
        config_fingerprint=spec.config_fingerprint,
        scope=scope,
        locality_disclosure=disclosure,
        matches_requested_locality=matches_requested_locality,
    )


def apply_session_default_preference(
    backend: JsonlSessionStore,
    session_key: str,
    config: Config,
    *,
    preset_name: str,
    reasoning_effort: str | None = None,
    clear_reasoning_effort: bool = False,
    expected_revision: int | None = None,
    preserve_newer_direct: bool = True,
) -> NextTurnPreferences | None:
    """Promote a ``session_default`` choice into ``NextTurnPreferences``.

    Preserves newer direct user preferences when ``expected_revision`` is stale or
    when ``preserve_newer_direct=True`` detects an existing direct preference.
    """
    spec = resolve_preset_spec(config, preset_name)
    validated_effort = validate_reasoning_effort(spec, reasoning_effort)

    current = read_preferences(backend, session_key)
    if (
        preserve_newer_direct
        and expected_revision is None
        and current is not None
        and "model_preset" in current.values
    ):
        return current

    updates: dict[str, Any] = {"model_preset": spec.name}
    removals: tuple[str, ...] = ()
    if validated_effort is not None:
        updates["reasoning_effort"] = validated_effort
    elif clear_reasoning_effort:
        removals = ("reasoning_effort",)

    return update_preferences(
        backend,
        session_key,
        updates,
        removals=removals,
        expected_revision=expected_revision,
    )


def recheck_model_choice(
    config: Config,
    recorded: ResolvedModelChoice,
    *,
    requested_locality: ModelLocality | None = None,
) -> ModelRoutingRecheckResult:
    """Re-verify a recorded ``ResolvedModelChoice`` before execution."""
    reasons: list[str] = []
    try:
        current_spec = resolve_preset_spec(config, recorded.preset)
    except ModelRoutingError:
        return ModelRoutingRecheckResult(
            ok=False,
            needs_review=True,
            reasons=["preset_unavailable"],
            current=None,
            detail=f"Recorded preset {recorded.preset!r} is no longer available.",
        )

    validated_effort: str | None = None
    try:
        validated_effort = validate_reasoning_effort(current_spec, recorded.reasoning_effort)
    except ModelRoutingError:
        reasons.append("reasoning_effort_unsupported")

    if current_spec.config_fingerprint != recorded.config_fingerprint:
        reasons.append("preset_remapped")

    if current_spec.locality != recorded.locality:
        reasons.append("locality_mismatch")
    elif requested_locality is not None and current_spec.locality != requested_locality:
        reasons.append("locality_mismatch")

    matches_requested = (
        current_spec.locality == requested_locality
        if requested_locality is not None
        else recorded.matches_requested_locality
    )
    current_choice = ResolvedModelChoice(
        preset=current_spec.name,
        provider=current_spec.provider,
        model=current_spec.model,
        locality=current_spec.locality,
        reasoning_effort=validated_effort,
        config_fingerprint=current_spec.config_fingerprint,
        scope=recorded.scope,
        locality_disclosure=format_locality_disclosure(
            current_spec.locality,
            current_spec.provider,
            current_spec.model,
        ),
        matches_requested_locality=matches_requested,
    )

    if reasons:
        return ModelRoutingRecheckResult(
            ok=False,
            needs_review=True,
            reasons=reasons,
            current=current_choice,
            detail=(
                "Recorded model choice requires review: " + ", ".join(reasons)
            ),
        )

    return ModelRoutingRecheckResult(
        ok=True,
        needs_review=False,
        reasons=[],
        current=current_choice,
        detail="Recorded model choice matches current configuration.",
    )


def superagent_model_routing_payload(config: Config) -> dict[str, Any]:
    """Build the ``superagent_model_routing`` payload for ``GET /api/settings``."""
    routing = config.superagent.model_routing

    def _safe_spec(name: str) -> ResolvedPresetSpec | None:
        try:
            return resolve_preset_spec(config, name)
        except ModelRoutingError:
            return None

    main_spec = _safe_spec(routing.main_assistant)
    main_locality: ModelLocality = main_spec.locality if main_spec is not None else "unknown"

    role_entries: dict[str, RoleModelDefaultConfig] = {}
    for std_role in STANDARD_ROUTING_ROLES:
        role_entries[std_role] = routing.role_defaults.get(
            std_role,
            RoleModelDefaultConfig(
                preset="default",
                reasoning_effort=None,
                description=_DEFAULT_ROLE_DESCRIPTIONS.get(std_role),
            ),
        )
    for role_name, role_cfg in routing.role_defaults.items():
        if role_name not in role_entries:
            role_entries[role_name] = role_cfg

    role_defaults_payload: dict[str, dict[str, Any]] = {}
    for role_name, role_cfg in role_entries.items():
        spec = _safe_spec(role_cfg.preset)
        role_defaults_payload[role_name] = {
            "preset": role_cfg.preset,
            "reasoning_effort": role_cfg.reasoning_effort,
            "description": role_cfg.description,
            "provider": spec.provider if spec is not None else "unknown",
            "model": spec.model if spec is not None else "",
            "locality": spec.locality if spec is not None else "unknown",
        }

    preset_names = ["default", *config.model_presets.keys()]
    available_presets: list[dict[str, Any]] = []
    for preset_name in preset_names:
        spec = resolve_preset_spec(config, preset_name)
        available_presets.append(
            {
                # Keep the ``default`` alias selectable; it shows the primary's model.
                "name": preset_name,
                "model": spec.model,
                "provider": spec.provider,
                "locality": spec.locality,
                "supported_reasoning_efforts": list(spec.supported_reasoning_efforts),
            }
        )

    return {
        "main_assistant": routing.main_assistant,
        "main_assistant_locality": main_locality,
        "role_defaults": role_defaults_payload,
        "available_presets": available_presets,
        "auto_approve_chats": config.superagent.dispatch.auto_approve_chats,
    }


def _extract_single_alias(
    mapping: Mapping[str, Any],
    snake: str,
    camel: str,
) -> tuple[bool, Any]:
    has_snake = snake in mapping
    has_camel = camel in mapping
    if has_snake and has_camel:
        raise ModelRoutingError(
            "invalid_request",
            f"Specify only one of {camel!r} or {snake!r}.",
        )
    if has_snake:
        return True, mapping[snake]
    if has_camel:
        return True, mapping[camel]
    return False, None


def update_model_routing_settings(
    config: Config,
    payload: Mapping[str, Any],
) -> Config:
    """Validate and update ``config.superagent.model_routing`` for future allocations."""
    if not isinstance(cast(object, payload), Mapping):
        raise ModelRoutingError("invalid_request", "Model routing payload must be an object.")

    allowed_top_keys = {
        "main_assistant",
        "mainAssistant",
        "role_defaults",
        "roleDefaults",
        "auto_approve_session_launch",
        "autoApproveSessionLaunch",  # Older phones may still send this.
        "auto_approve_chats",
        "autoApproveChats",
    }
    unexpected = set(payload.keys()) - allowed_top_keys
    if unexpected:
        raise ModelRoutingError(
            "invalid_request",
            f"Unexpected model routing fields: {', '.join(sorted(unexpected))}",
        )

    current = config.superagent.model_routing
    has_main, raw_main = _extract_single_alias(payload, "main_assistant", "mainAssistant")
    if has_main:
        if not isinstance(raw_main, str) or not raw_main.strip():
            raise ModelRoutingError(
                "invalid_preset",
                "main_assistant must be a non-empty preset name.",
            )
        main_assistant = raw_main.strip()
        resolve_preset_spec(config, main_assistant)
    else:
        main_assistant = current.main_assistant

    updated_roles: dict[str, RoleModelDefaultConfig] = dict(current.role_defaults)
    has_roles, raw_roles = _extract_single_alias(payload, "role_defaults", "roleDefaults")
    if has_roles:
        if not isinstance(raw_roles, Mapping):
            raise ModelRoutingError(
                "invalid_request",
                "role_defaults must be an object mapping role slugs to defaults.",
            )
        typed_roles = cast(Mapping[object, object], raw_roles)
        for raw_role, raw_entry in typed_roles.items():
            if not isinstance(raw_role, str) or ROLE_SLUG_RE.fullmatch(raw_role) is None:
                raise ModelRoutingError(
                    "invalid_role",
                    f"Invalid routing role {raw_role!r}; must match ^[a-z0-9][a-z0-9_-]{{0,31}}$.",
                )
            if not isinstance(raw_entry, Mapping):
                raise ModelRoutingError(
                    "invalid_request",
                    f"role_defaults[{raw_role!r}] must be an object.",
                )
            entry_map = cast(Mapping[str, Any], raw_entry)
            allowed_entry_keys = {
                "preset",
                "reasoning_effort",
                "reasoningEffort",
                "description",
            }
            extra_entry = set(entry_map.keys()) - allowed_entry_keys
            if extra_entry:
                raise ModelRoutingError(
                    "invalid_request",
                    f"Unexpected fields in role_defaults[{raw_role!r}]: "
                    f"{', '.join(sorted(extra_entry))}",
                )
            raw_preset = entry_map.get("preset")
            if not isinstance(raw_preset, str) or not raw_preset.strip():
                raise ModelRoutingError(
                    "invalid_preset",
                    f"role_defaults[{raw_role!r}].preset must be a non-empty string.",
                )
            preset_name = raw_preset.strip()
            spec = resolve_preset_spec(config, preset_name)

            has_effort, raw_effort = _extract_single_alias(
                entry_map, "reasoning_effort", "reasoningEffort"
            )
            if has_effort:
                if raw_effort is not None and not isinstance(raw_effort, str):
                    raise ModelRoutingError(
                        "invalid_reasoning_effort",
                        f"role_defaults[{raw_role!r}].reasoning_effort must be a string or null.",
                    )
                validated_effort = validate_reasoning_effort(spec, raw_effort)
            else:
                existing_role = updated_roles.get(raw_role)
                existing_effort = existing_role.reasoning_effort if existing_role else None
                validated_effort = (
                    validate_reasoning_effort(spec, existing_effort)
                    if existing_effort is not None
                    else None
                )

            if "description" in entry_map:
                raw_desc = entry_map.get("description")
                if raw_desc is not None and not isinstance(raw_desc, str):
                    raise ModelRoutingError(
                        "invalid_request",
                        f"role_defaults[{raw_role!r}].description must be a string or null.",
                    )
                description: str | None = raw_desc
            else:
                existing_role = updated_roles.get(raw_role)
                description = (
                    existing_role.description
                    if existing_role is not None
                    else _DEFAULT_ROLE_DESCRIPTIONS.get(raw_role)
                )

            updated_roles[raw_role] = RoleModelDefaultConfig(
                preset=preset_name,
                reasoning_effort=validated_effort,
                description=description,
            )

    has_auto, raw_auto = _extract_single_alias(
        payload,
        "auto_approve_chats",
        "autoApproveChats",
    )
    if has_auto:
        if not isinstance(raw_auto, bool):
            raise ModelRoutingError(
                "invalid_request",
                "auto_approve_chats must be a boolean.",
            )
        config.superagent.dispatch.auto_approve_chats = raw_auto

    config.superagent.model_routing = SuperAgentModelRoutingConfig(
        main_assistant=main_assistant,
        role_defaults=updated_roles,
    )
    return config


__all__ = [
    "ChoiceLifetime",
    "FOREGROUND_ROLE_ROUTING_MAP",
    "ModelRoutingError",
    "ModelRoutingRecheckResult",
    "ROLE_SLUG_RE",
    "ResolvedModelChoice",
    "ResolvedPresetSpec",
    "STANDARD_ROUTING_ROLES",
    "apply_session_default_preference",
    "canonical_routing_preset_name",
    "format_locality_disclosure",
    "recheck_model_choice",
    "resolve_foreground_role_default",
    "resolve_preset_spec",
    "resolve_routing_choice",
    "superagent_model_routing_payload",
    "update_model_routing_settings",
    "validate_reasoning_effort",
]
