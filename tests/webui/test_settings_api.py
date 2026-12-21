from __future__ import annotations

import builtins
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from kohaku.config.loader import load_config, save_config
from kohaku.config.schema import Config, InlineFallbackConfig, ModelPresetConfig
from kohaku.llm_usage import get_llm_usage_store
from kohaku.llm_usage.models import LLMCallRecord
from kohaku.providers.base import LLMUsage
from kohaku.providers.oauth_model_catalog import OAuthModelCatalogSnapshot
from kohaku.providers.registry import ProviderModelSpec, find_by_name
from kohaku.session.manager import SessionManager
from kohaku.session.model_selection import SESSION_MODEL_PRESET_METADATA_KEY
from kohaku.webui.settings_api import (
    WebUISettingsError,
    _docs_version,
    _model_catalog_kind,
    _oauth_provider_status,
    _reasoning_effort_values_for,
    complete_oauth_provider,
    create_model_configuration,
    create_provider_settings,
    delete_model_configuration,
    login_oauth_provider,
    logout_oauth_provider,
    migrate_model_configurations,
    provider_models_payload,
    settings_payload,
    settings_usage_payload,
    toggle_provider_model,
    update_agent_settings,
    update_api_settings,
    update_model_call_order,
    update_model_configuration,
    update_network_safety_settings,
    update_provider_settings,
    update_transcription_settings,
    update_web_search_settings,
)
from kohaku.webui.settings_services import WebUIOAuthFlowRegistry

DYNAMIC_PROVIDER_NAME = "my-company-api"
DYNAMIC_PROVIDER_API_BASE = "https://example.test/v1"


@pytest.fixture
def oauth_flows() -> WebUIOAuthFlowRegistry:
    return WebUIOAuthFlowRegistry()


def test_settings_payload_propagates_preset_resolution_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = Config()
    monkeypatch.setattr("kohaku.webui.settings_api.load_config", lambda: config)
    monkeypatch.setattr(
        Config,
        "resolve_preset",
        lambda _self: (_ for _ in ()).throw(RuntimeError("invalid preset")),
    )

    with pytest.raises(RuntimeError, match="invalid preset"):
        settings_payload()


def test_docs_version_uses_released_versions_and_falls_back_for_dev() -> None:
    assert _docs_version("0.2.3") == "0.2.3"
    assert _docs_version("0.2.3.post1") == "0.2.3.post1"
    assert _docs_version("0.2.3.dev0") == "latest"
    assert _docs_version("0.2.3+editable") == "latest"


def test_kimi_k3_only_offers_supported_reasoning_effort_values() -> None:
    assert _reasoning_effort_values_for("moonshot", "kimi-k3") == ["", "max"]


def test_settings_payload_includes_versioned_docs(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    monkeypatch.setattr("kohaku.webui.settings_api.__version__", "0.2.3")

    payload = settings_payload()

    assert payload["docs"] == {
        "version": "0.2.3",
        "base_url": "https://github.com/JadenChun/nanobot-custom/blob/staging/docs",
        "chat_apps_url": "https://github.com/JadenChun/nanobot-custom/blob/staging/docs/chat-apps.md",
        "latest_url": "https://github.com/JadenChun/nanobot-custom/blob/staging/docs",
    }


def test_settings_payload_exposes_edenai_provider(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.edenai.api_key = "eden-test-key"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()
    edenai = next(row for row in payload["providers"] if row["name"] == "edenai")

    assert edenai["label"] == "Eden AI"
    assert edenai["configured"] is True
    assert edenai["default_api_base"] == "https://api.edenai.run/v3"
    assert edenai["model_catalog"] == "catalog"
    assert edenai["model_selectable"] is True


def test_settings_payload_exposes_orcarouter_provider(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.orcarouter.api_key = "sk-orca-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()
    orcarouter = next(row for row in payload["providers"] if row["name"] == "orcarouter")

    assert orcarouter["label"] == "OrcaRouter"
    assert orcarouter["configured"] is True
    assert orcarouter["default_api_base"] == "https://api.orcarouter.ai/v1"
    assert orcarouter["model_catalog"] == "catalog"
    assert orcarouter["model_selectable"] is True


def test_settings_payload_includes_relocated_capabilities(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.api.port = 9910
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "secret")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public")

    payload = settings_payload()

    assert payload["api"]["port"] == 9910
    assert payload["api"]["api_key_hint"] is None
    assert payload["observability"]["provider"] == "langfuse"
    assert payload["observability"]["configured"] is True


def test_settings_payload_exposes_modelscope_image_model(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()
    providers = {row["name"]: row for row in payload["image_generation"]["providers"]}

    assert providers["modelscope"]["models"] == ["Qwen/Qwen-Image-2512"]
    assert providers["modelscope"]["default_model"] == "Qwen/Qwen-Image-2512"


def test_update_api_settings_requires_key_for_network_access(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    with pytest.raises(WebUISettingsError, match="API key"):
        update_api_settings({"host": ["0.0.0.0"], "port": ["8900"]})

    payload = update_api_settings(
        {
            "host": ["0.0.0.0"],
            "port": ["9900"],
            "api_key": ["secret-token"],
        }
    )
    saved = load_config(config_path)
    assert saved.api.host == "0.0.0.0"
    assert saved.api.port == 9900
    assert saved.api.api_key == "secret-token"
    assert payload["api"]["api_key_hint"]


def test_update_api_settings_requires_key_for_specific_network_interface(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    with pytest.raises(WebUISettingsError, match="API key"):
        update_api_settings({"host": ["192.168.1.10"], "port": ["8900"]})


def test_update_api_settings_allows_alternate_loopback_without_key(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    update_api_settings({"host": ["127.0.0.2"], "port": ["8900"]})

    assert load_config(config_path).api.host == "127.0.0.2"


def _dynamic_provider_config(
    *,
    api_base: str = DYNAMIC_PROVIDER_API_BASE,
    defaults: bool = False,
) -> Config:
    raw_config = {
        "providers": {
            DYNAMIC_PROVIDER_NAME: {
                "apiBase": api_base,
            }
        }
    }
    if defaults:
        raw_config["agents"] = {
            "defaults": {
                "provider": DYNAMIC_PROVIDER_NAME,
                "model": "gpt-4o-mini",
            }
        }
    return Config.model_validate(raw_config)


def test_create_model_configuration_accepts_legacy_label_without_changing_call_order(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.agents.defaults.model = "openai/gpt-4o"
    config.agents.defaults.provider = "openai"
    config.providers.openai.api_key = "sk-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = create_model_configuration(
        {
            "label": ["Fast writing"],
            "provider": ["openai"],
            "model": ["openai/gpt-4.1-mini"],
        }
    )

    assert payload["agent"]["model_preset"] == "default"
    assert payload["agent"]["model"] == "openai/gpt-4o"
    assert payload["created_model_preset"] == "fast-writing"
    rows = {row["name"]: row for row in payload["model_presets"]}
    assert rows["fast-writing"]["label"] == "fast-writing"

    saved = load_config(config_path)
    assert saved.agents.defaults.model_preset is None
    assert saved.model_presets["fast-writing"].model == "openai/gpt-4.1-mini"
    assert saved.model_presets["fast-writing"].provider == "openai"

    with pytest.raises(WebUISettingsError) as duplicate:
        create_model_configuration(
            {
                "label": ["Fast writing"],
                "provider": ["openai"],
                "model": ["openai/gpt-4.1-mini"],
            }
        )
    assert duplicate.value.status == 409


def test_first_model_configuration_replaces_unused_schema_default(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.openai.api_key = "sk-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = create_model_configuration(
        {
            "name": ["openai"],
            "provider": ["openai"],
            "model": ["openai/gpt-4.1"],
        }
    )

    assert payload["model_call_order"] == ["openai"]
    assert payload["model_call_order_editable"] is True
    assert payload["agent"]["model_preset"] == "openai"
    saved = load_config(config_path)
    assert saved.agents.defaults.model_preset == "openai"
    assert saved.agents.defaults.fallback_models == []
    assert saved.model_presets["openai"].model == "openai/gpt-4.1"


def test_create_model_configuration_preserves_canonical_name(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.openai.api_key = "sk-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = create_model_configuration(
        {
            "name": ["Fast Writing"],
            "provider": ["openai"],
            "model": ["openai/gpt-4.1-mini"],
        }
    )

    assert payload["created_model_preset"] == "Fast Writing"
    rows = {row["name"]: row for row in payload["model_presets"]}
    assert rows["Fast Writing"]["label"] == "Fast Writing"
    assert "Fast Writing" in load_config(config_path).model_presets

    with pytest.raises(WebUISettingsError) as duplicate:
        create_model_configuration(
            {
                "name": ["fast writing"],
                "provider": ["openai"],
                "model": ["openai/gpt-4.1-mini"],
            }
        )
    assert duplicate.value.status == 409


def test_create_model_configuration_accepts_dynamic_custom_provider(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(_dynamic_provider_config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = create_model_configuration(
        {
            "label": ["Tenant model"],
            "provider": [DYNAMIC_PROVIDER_NAME],
            "model": ["gpt-4o-mini"],
        }
    )

    assert payload["agent"]["model_preset"] == "tenant-model"
    assert payload["created_model_preset"] == "tenant-model"
    saved = load_config(config_path)
    assert saved.model_presets["tenant-model"].provider == DYNAMIC_PROVIDER_NAME
    assert saved.model_presets["tenant-model"].model == "gpt-4o-mini"


def test_create_model_configuration_rejects_dynamic_custom_provider_without_api_base(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config.model_validate(
        {
            "providers": {
                DYNAMIC_PROVIDER_NAME: {
                    "apiKey": "sk-test",
                }
            }
        }
    )
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    with pytest.raises(WebUISettingsError, match="provider is not configured"):
        create_model_configuration(
            {
                "label": ["Tenant model"],
                "provider": [DYNAMIC_PROVIDER_NAME],
                "model": ["gpt-4o-mini"],
            }
        )


def test_create_model_configuration_rejects_unconfigured_provider(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    with pytest.raises(WebUISettingsError, match="provider is not configured"):
        create_model_configuration(
            {
                "label": ["Deep"],
                "provider": ["openai"],
                "model": ["openai/gpt-4.1"],
            }
        )


def test_update_model_configuration_edits_named_preset_without_selecting(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.openai.api_key = "sk-test"
    config.model_presets["codex"] = ModelPresetConfig(
        provider="openai",
        model="openai/gpt-4.1",
    )
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    monkeypatch.setattr(
        "kohaku.webui.settings_api._oauth_provider_status",
        lambda spec: {
            "configured": spec.name == "openai_codex",
            "account": "acct-test",
            "expires_at": 123,
            "login_supported": True,
        },
    )

    payload = update_model_configuration(
        {
            "name": ["codex"],
            "label": ["Codex"],
            "provider": ["openai_codex"],
            "model": ["openai-codex/gpt-5.5"],
        }
    )

    assert payload["agent"]["model_preset"] == "default"
    assert payload["agent"]["model"] == "anthropic/claude-opus-4-5"
    saved = load_config(config_path)
    assert saved.agents.defaults.model_preset is None
    assert saved.model_presets["codex"].provider == "openai_codex"
    assert saved.model_presets["codex"].model == "openai-codex/gpt-5.5"


def test_update_model_configuration_renames_preset_and_config_references(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.model_presets = {
        "openai": ModelPresetConfig(model="openai/gpt-4.1"),
        "backup": ModelPresetConfig(model="anthropic/claude-sonnet-4"),
    }
    defaults = config.agents.defaults
    defaults.model_preset = "openai"
    defaults.fallback_models = ["backup", "openai"]
    defaults.dream.model_override = "openai"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    session_manager = SessionManager(
        tmp_path / "workspace",
        sessions_root=tmp_path / "sessions",
    )
    session = session_manager.get_or_create("websocket:selected")
    session.metadata[SESSION_MODEL_PRESET_METADATA_KEY] = "openai"
    session_manager.save(session)

    payload = update_model_configuration(
        {"name": ["openai"], "new_name": ["Codex"]},
        rename_model_preset=session_manager.rename_model_preset,
    )

    assert payload["agent"]["model_preset"] == "Codex"
    assert payload["model_call_order"] == ["Codex", "backup", "Codex"]
    assert [row["name"] for row in payload["model_presets"]] == [
        "default",
        "Codex",
        "backup",
    ]
    saved = load_config(config_path)
    assert list(saved.model_presets) == ["Codex", "backup"]
    assert saved.agents.defaults.model_preset == "Codex"
    assert saved.agents.defaults.fallback_models == ["backup", "Codex"]
    assert saved.agents.defaults.dream.model_override == "Codex"
    persisted = SessionManager(
        tmp_path / "workspace",
        sessions_root=tmp_path / "sessions",
    ).get_or_create("websocket:selected")
    assert persisted.metadata[SESSION_MODEL_PRESET_METADATA_KEY] == "Codex"


def test_update_model_configuration_rejects_duplicate_rename(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.model_presets = {
        "openai": ModelPresetConfig(model="openai/gpt-4.1"),
        "Codex": ModelPresetConfig(model="openai/gpt-5.5"),
    }
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    with pytest.raises(WebUISettingsError) as duplicate:
        update_model_configuration({"name": ["openai"], "new_name": ["codex"]})

    assert duplicate.value.status == 409
    assert set(load_config(config_path).model_presets) == {"openai", "Codex"}


def test_update_model_configuration_rolls_back_sessions_when_config_save_fails(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config(model_presets={"openai": ModelPresetConfig(model="openai/gpt-4.1")})
    save_config(config, config_path)
    calls: list[tuple[str, str]] = []

    def fail_save(_config: Config, _path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("kohaku.webui.settings_api._save_settings_config", fail_save)

    with pytest.raises(OSError, match="disk full"):
        update_model_configuration(
            {"name": ["openai"], "new_name": ["Codex"]},
            config_path=config_path,
            rename_model_preset=lambda old, new: calls.append((old, new)) or 1,
        )

    assert calls == [("openai", "Codex"), ("Codex", "openai")]
    assert list(load_config(config_path).model_presets) == ["openai"]


def test_settings_payload_exposes_named_model_call_order(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.model_presets = {
        "primary": ModelPresetConfig(model="openai/gpt-4.1", provider="openai"),
        "backup": ModelPresetConfig(model="anthropic/claude-sonnet-4", provider="anthropic"),
    }
    config.agents.defaults.model_preset = "primary"
    config.agents.defaults.fallback_models = ["backup", "backup"]
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()

    assert payload["model_call_order"] == ["primary", "backup", "backup"]
    assert payload["model_call_order_editable"] is True


def test_update_model_call_order_sets_primary_and_fallbacks(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.model_presets = {
        "primary": ModelPresetConfig(model="openai/gpt-4.1", provider="openai"),
        "backup": ModelPresetConfig(model="anthropic/claude-sonnet-4", provider="anthropic"),
    }
    config.agents.defaults.model_preset = "primary"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = update_model_call_order({"order": [json.dumps(["backup", "primary"])]})

    assert payload["model_call_order"] == ["backup", "primary"]
    saved = load_config(config_path)
    assert saved.agents.defaults.model_preset == "backup"
    assert saved.agents.defaults.fallback_models == ["primary"]


def test_update_model_call_order_activates_existing_named_preset(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.model_presets["backup"] = ModelPresetConfig(model="openai/gpt-4.1-mini")
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = update_model_call_order({"order": [json.dumps(["backup"])]})

    assert payload["model_call_order"] == ["backup"]
    assert payload["model_call_order_editable"] is True
    assert load_config(config_path).agents.defaults.model_preset == "backup"


def test_update_model_call_order_preserves_real_legacy_configuration(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.openai.api_key = "sk-test"
    config.agents.defaults.model = "openai/gpt-4o"
    config.agents.defaults.provider = "openai"
    config.model_presets["backup"] = ModelPresetConfig(
        model="openai/gpt-4.1-mini",
        provider="openai",
    )
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    with pytest.raises(WebUISettingsError) as error:
        update_model_call_order({"order": [json.dumps(["backup"])]})

    assert error.value.status == 409
    saved = load_config(config_path)
    assert saved.agents.defaults.model_preset is None
    assert saved.agents.defaults.model == "openai/gpt-4o"


def test_migrate_model_configurations_preserves_legacy_chain(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.agents.defaults.model = "openai/gpt-4o"
    config.agents.defaults.provider = "openai"
    config.agents.defaults.max_tokens = 4096
    config.agents.defaults.temperature = 0.25
    config.agents.defaults.fallback_models = [
        InlineFallbackConfig(
            model="anthropic/claude-sonnet-4",
            provider="anthropic",
        )
    ]
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    legacy_payload = settings_payload()
    assert legacy_payload["model_call_order"] == []
    assert legacy_payload["model_call_order_editable"] is False
    assert legacy_payload["model_configuration_migratable"] is True

    payload = migrate_model_configurations()

    assert payload["model_call_order_editable"] is True
    assert payload["model_call_order"] == ["gpt-4o", "claude-sonnet-4"]
    saved = load_config(config_path)
    assert saved.agents.defaults.model_preset == "gpt-4o"
    assert saved.agents.defaults.fallback_models == ["claude-sonnet-4"]
    assert saved.model_presets["gpt-4o"].temperature == 0.25
    assert saved.model_presets["claude-sonnet-4"].max_tokens == 4096
    assert saved.model_presets["claude-sonnet-4"].temperature == 0.25

    repeated = migrate_model_configurations()
    assert repeated["model_call_order"] == ["gpt-4o", "claude-sonnet-4"]
    assert set(load_config(config_path).model_presets) == {"gpt-4o", "claude-sonnet-4"}


def test_schema_default_is_not_exposed_or_materialized_as_legacy_configuration(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()

    assert payload["model_configuration_migratable"] is False
    assert payload["model_call_order_editable"] is False
    with pytest.raises(WebUISettingsError) as error:
        migrate_model_configurations()

    assert error.value.status == 409
    saved = load_config(config_path)
    assert saved.agents.defaults.model_preset is None
    assert saved.model_presets == {}


def test_model_configuration_advanced_options_round_trip(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.openai.api_key = "sk-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    created = create_model_configuration(
        {
            "label": ["Reasoning"],
            "provider": ["openai"],
            "model": ["openai/o3"],
            "max_tokens": ["16384"],
            "context_window_tokens": ["262144"],
            "temperature": ["0.4"],
            "reasoning_effort": ["high"],
        }
    )
    row = next(row for row in created["model_presets"] if row["name"] == "reasoning")
    assert row["max_tokens"] == 16384
    assert row["context_window_tokens"] == 262144
    assert row["temperature"] == 0.4
    assert row["reasoning_effort"] == "high"

    updated = update_model_configuration(
        {
            "name": ["reasoning"],
            "max_tokens": ["8192"],
            "temperature": ["0"],
            "reasoning_effort": [""],
        }
    )
    row = next(row for row in updated["model_presets"] if row["name"] == "reasoning")
    assert row["max_tokens"] == 8192
    assert row["temperature"] == 0
    assert row["reasoning_effort"] is None


def test_delete_model_configuration_requires_removing_it_from_call_order(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.model_presets = {
        "primary": ModelPresetConfig(model="openai/gpt-4.1"),
        "spare": ModelPresetConfig(model="openai/gpt-4.1-mini"),
    }
    config.agents.defaults.model_preset = "primary"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    with pytest.raises(WebUISettingsError) as referenced:
        delete_model_configuration({"name": ["primary"]})
    assert referenced.value.status == 409

    payload = delete_model_configuration({"name": ["spare"]})
    assert {row["name"] for row in payload["model_presets"]} == {"default", "primary"}
    assert "spare" not in load_config(config_path).model_presets


def test_update_provider_settings_updates_dynamic_custom_provider(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(_dynamic_provider_config(api_base="https://old.example/v1"), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = update_provider_settings(
        {
            "provider": [DYNAMIC_PROVIDER_NAME],
            "apiBase": ["https://new.example/v1"],
            "apiKey": ["sk-test"],
        }
    )

    providers = {row["name"]: row for row in payload["providers"]}
    assert providers[DYNAMIC_PROVIDER_NAME]["api_base"] == "https://new.example/v1"
    assert providers[DYNAMIC_PROVIDER_NAME]["api_key_hint"] == "••••"
    saved = load_config(config_path)
    dynamic_provider = saved.providers.model_extra[DYNAMIC_PROVIDER_NAME]
    assert dynamic_provider.api_base == "https://new.example/v1"
    assert dynamic_provider.api_key == "sk-test"


def test_create_provider_settings_persists_custom_advanced_options(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = create_provider_settings(
        {
            "name": ["Company Gateway"],
            "apiBase": ["https://gateway.example/v1"],
            "apiKey": ["sk-company"],
            "proxy": ["http://127.0.0.1:7890"],
            "extraHeaders": [json.dumps({"X-Tenant": "engineering"})],
            "extraBody": [json.dumps({"service_tier": "priority"})],
            "extraQuery": [json.dumps({"api-version": "2026-01-01"})],
            "thinkingStyle": ["enable_thinking"],
        }
    )

    provider_name = payload["created_provider"]
    row = next(provider for provider in payload["providers"] if provider["name"] == provider_name)
    assert row["label"] == "Company Gateway"
    assert row["is_custom"] is True
    assert row["advanced_fields"] == [
        "extra_headers",
        "extra_body",
        "extra_query",
        "proxy",
        "thinking_style",
    ]
    assert row["extra_headers"] == {"X-Tenant": "engineering"}
    assert row["extra_body"] == {"service_tier": "priority"}
    assert row["extra_query"] == {"api-version": "2026-01-01"}

    saved = load_config(config_path).providers.model_extra[provider_name]
    assert saved.display_name == "Company Gateway"
    assert saved.api_key == "sk-company"
    assert saved.api_base == "https://gateway.example/v1"
    assert saved.proxy == "http://127.0.0.1:7890"
    assert saved.extra_headers == {"X-Tenant": "engineering"}
    assert saved.extra_body == {"service_tier": "priority"}
    assert saved.extra_query == {"api-version": "2026-01-01"}
    assert saved.thinking_style == "enable_thinking"


def test_provider_settings_redacts_and_preserves_structured_secrets(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.openai.api_key = "sk-openai"
    config.providers.openai.extra_headers = {
        "Authorization": "Bearer header-secret",
        "X-Trace": "visible",
    }
    config.providers.openai.extra_body = {
        "access_token": "body-secret",
        "metadata": {
            "client_secret": "nested-secret",
            "label": "visible",
        },
    }
    config.providers.openai.extra_query = {
        "api_key": "query-secret",
        "api-version": "2026-01-01",
    }
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()
    row = next(provider for provider in payload["providers"] if provider["name"] == "openai")
    serialized_row = json.dumps(row, ensure_ascii=False)

    assert "header-secret" not in serialized_row
    assert "body-secret" not in serialized_row
    assert "nested-secret" not in serialized_row
    assert "query-secret" not in serialized_row
    assert row["extra_headers"]["X-Trace"] == "visible"
    assert row["extra_body"]["metadata"]["label"] == "visible"
    assert row["extra_query"]["api-version"] == "2026-01-01"

    row["extra_headers"]["X-Trace"] = "updated"
    row["extra_body"]["access_token"] = "replacement-secret"
    row["extra_body"]["metadata"]["label"] = "updated"
    row["extra_query"]["api-version"] = "2026-07-24"
    update_provider_settings(
        {
            "provider": ["openai"],
            "extraHeaders": [json.dumps(row["extra_headers"], ensure_ascii=False)],
            "extraBody": [json.dumps(row["extra_body"], ensure_ascii=False)],
            "extraQuery": [json.dumps(row["extra_query"], ensure_ascii=False)],
        }
    )

    saved = load_config(config_path).providers.openai
    assert saved.extra_headers == {
        "Authorization": "Bearer header-secret",
        "X-Trace": "updated",
    }
    assert saved.extra_body == {
        "access_token": "replacement-secret",
        "metadata": {
            "client_secret": "nested-secret",
            "label": "updated",
        },
    }
    assert saved.extra_query == {
        "api_key": "query-secret",
        "api-version": "2026-07-24",
    }


def test_update_provider_settings_persists_provider_specific_advanced_options(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.openai.api_key = "sk-openai"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    update_provider_settings(
        {
            "provider": ["openai"],
            "apiType": ["responses"],
            "proxy": ["http://127.0.0.1:7890"],
            "extraHeaders": [json.dumps({"X-Trace": "enabled"})],
            "extraBody": [json.dumps({"service_tier": "priority"})],
            "extraQuery": [json.dumps({"trace": "true"})],
        }
    )
    update_provider_settings(
        {
            "provider": ["bedrock"],
            "region": ["us-west-2"],
            "profile": ["production"],
            "extraBody": [json.dumps({"guardrailIdentifier": "guardrail-1"})],
        }
    )

    saved = load_config(config_path)
    assert saved.providers.openai.api_type == "responses"
    assert saved.providers.openai.proxy == "http://127.0.0.1:7890"
    assert saved.providers.openai.extra_headers == {"X-Trace": "enabled"}
    assert saved.providers.openai.extra_body == {"service_tier": "priority"}
    assert saved.providers.openai.extra_query == {"trace": "true"}
    assert saved.providers.bedrock.region == "us-west-2"
    assert saved.providers.bedrock.profile == "production"
    assert saved.providers.bedrock.extra_body == {"guardrailIdentifier": "guardrail-1"}


@pytest.mark.parametrize(
    ("provider_name", "config_attr"),
    [
        ("openai_codex", "openai_codex"),
        ("xai_grok", "xai_grok"),
    ],
)
def test_update_provider_settings_updates_and_clears_oauth_proxy(
    provider_name: str,
    config_attr: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    getattr(config.providers, config_attr).proxy = "http://127.0.0.1:7000"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    monkeypatch.setattr(
        "kohaku.webui.settings_api._oauth_provider_status",
        lambda _spec: {
            "configured": False,
            "account": None,
            "expires_at": None,
            "login_supported": True,
        },
    )

    payload = update_provider_settings(
        {
            "provider": [provider_name],
            "proxy": [" http://127.0.0.1:7890 "],
            "extraBody": [json.dumps({"tools": []})],
        }
    )

    providers = {row["name"]: row for row in payload["providers"]}
    assert providers[provider_name]["proxy"] == "http://127.0.0.1:7890"
    assert getattr(load_config(config_path).providers, config_attr).proxy == (
        "http://127.0.0.1:7890"
    )
    assert providers[provider_name]["extra_body"] == {"tools": []}
    assert getattr(load_config(config_path).providers, config_attr).extra_body == {"tools": []}

    cleared = update_provider_settings({"provider": [provider_name], "proxy": ["  "]})

    providers = {row["name"]: row for row in cleared["providers"]}
    assert providers[provider_name]["proxy"] is None
    assert getattr(load_config(config_path).providers, config_attr).proxy is None


def test_update_provider_settings_keeps_oauth_credentials_read_only(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    with pytest.raises(WebUISettingsError, match="only supports proxy and extra_body settings"):
        update_provider_settings({"provider": ["openai_codex"], "apiKey": ["not-allowed"]})


def test_update_agent_settings_accepts_context_window_options(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = update_agent_settings({"context_window_tokens": ["200000"]})

    assert payload["agent"]["context_window_tokens"] == 200000
    saved = load_config(config_path)
    assert saved.agents.defaults.context_window_tokens == 200000


def test_update_agent_settings_marks_timezone_as_manual(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "kohaku.config.timezone.get_localzone_name",
        lambda: "Asia/Shanghai",
    )
    config_path = tmp_path / "config.json"
    config = Config.model_validate({
        "agents": {"defaults": {"timezone": "UTC", "timezoneMode": "auto"}},
    })
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    initial = load_config(config_path)
    assert initial.agents.defaults.timezone == "Asia/Shanghai"
    assert initial.agents.defaults.timezone_mode == "auto"

    payload = update_agent_settings({"timezone": ["Asia/Shanghai"]})

    assert payload["requires_restart"] is False
    saved = load_config(config_path)
    assert saved.agents.defaults.timezone == "Asia/Shanghai"
    assert saved.agents.defaults.timezone_mode == "manual"


def test_update_agent_settings_changed_timezone_requires_restart(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("kohaku.config.timezone.get_localzone_name", lambda: "Asia/Shanghai")
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    initial = load_config(config_path)
    assert initial.agents.defaults.timezone == "UTC"
    assert initial.agents.defaults.timezone_mode == "manual"

    payload = update_agent_settings({"timezone": ["Asia/Shanghai"]})

    assert payload["requires_restart"] is True
    saved = load_config(config_path)
    assert saved.agents.defaults.timezone == "Asia/Shanghai"
    assert saved.agents.defaults.timezone_mode == "manual"


def test_update_model_configuration_preserves_custom_context_windows(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.model_presets["codex"] = ModelPresetConfig(
        provider="openai",
        model="openai/gpt-4.1",
    )
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = update_model_configuration(
        {
            "name": ["codex"],
            "context_window_tokens": ["128000"],
        }
    )

    rows = {row["name"]: row for row in payload["model_presets"]}
    assert rows["codex"]["context_window_tokens"] == 128000
    saved = load_config(config_path)
    assert saved.model_presets["codex"].context_window_tokens == 128000


def test_update_context_window_rejects_unknown_values(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    with pytest.raises(
        WebUISettingsError,
        match="context_window_tokens must be 65536, 200000, 262144, 500000, or 1048576",
    ):
        update_agent_settings({"context_window_tokens": ["128000"]})


def test_update_model_configuration_rejects_default_preset(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    with pytest.raises(WebUISettingsError, match="model configuration is required"):
        update_model_configuration({"name": ["default"], "model": ["openai/gpt-4.1"]})


def test_settings_payload_includes_oauth_provider_status(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    def fake_oauth_status(spec):
        if spec.name == "openai_codex":
            return {
                "configured": True,
                "account": "acct-test",
                "expires_at": 123,
                "login_supported": True,
            }
        return {
            "configured": False,
            "account": None,
            "expires_at": None,
            "login_supported": True,
        }

    monkeypatch.setattr("kohaku.webui.settings_api._oauth_provider_status", fake_oauth_status)

    payload = settings_payload()
    providers = {row["name"]: row for row in payload["providers"]}

    assert providers["openai_codex"]["auth_type"] == "oauth"
    assert providers["openai_codex"]["configured"] is True
    assert providers["openai_codex"]["oauth_account"] == "acct-test"


def test_settings_payload_includes_dynamic_custom_provider(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(_dynamic_provider_config(defaults=True), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()
    providers = {row["name"]: row for row in payload["providers"]}

    assert payload["agent"]["provider"] == DYNAMIC_PROVIDER_NAME
    assert payload["agent"]["resolved_provider"] == DYNAMIC_PROVIDER_NAME
    assert providers[DYNAMIC_PROVIDER_NAME]["configured"] is True
    assert providers[DYNAMIC_PROVIDER_NAME]["api_key_required"] is False
    assert providers[DYNAMIC_PROVIDER_NAME]["api_base"] == DYNAMIC_PROVIDER_API_BASE


def test_settings_payload_resolves_provider_for_each_auto_preset(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = _dynamic_provider_config()
    config.model_presets["fast"] = ModelPresetConfig(
        provider="auto",
        model=f"{DYNAMIC_PROVIDER_NAME}/gpt-4",
    )
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()
    presets = {row["name"]: row for row in payload["model_presets"]}

    assert presets["fast"]["provider"] == "auto"
    assert presets["fast"]["resolved_provider"] == DYNAMIC_PROVIDER_NAME


def test_settings_payload_groups_opencode_compatibility_alias(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()
    opencode_rows = [row for row in payload["providers"] if row["label"].startswith("OpenCode")]

    assert [(row["name"], row["label"]) for row in opencode_rows] == [
        ("opencode", "OpenCode Zen"),
        ("opencode_go", "OpenCode Go"),
    ]


def test_settings_payload_keeps_configured_opencode_legacy_alias(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "config.json"
    config = Config.model_validate(
        {
            "providers": {"opencodeZen": {"apiKey": "legacy-key"}},
            "agents": {
                "defaults": {
                    "provider": "opencode_zen",
                    "model": "opencode/deepseek-v4-pro",
                }
            },
        }
    )
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()
    zen_rows = [row for row in payload["providers"] if row["label"] == "OpenCode Zen"]

    assert len(zen_rows) == 1
    assert zen_rows[0]["name"] == "opencode_zen"
    assert zen_rows[0]["configured"] is True


def test_settings_payload_marks_dynamic_custom_provider_without_api_base_unconfigured(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config.model_validate(
        {
            "providers": {
                DYNAMIC_PROVIDER_NAME: {
                    "apiKey": "sk-test",
                }
            }
        }
    )
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()
    providers = {row["name"]: row for row in payload["providers"]}

    assert providers[DYNAMIC_PROVIDER_NAME]["configured"] is False
    assert providers[DYNAMIC_PROVIDER_NAME]["api_key_hint"] == "••••"
    assert providers[DYNAMIC_PROVIDER_NAME]["api_base"] is None


def test_settings_payload_includes_network_safety_fields(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.tools.webui_allow_local_service_access = False
    config.tools.ssrf_whitelist = ["100.64.0.0/10"]
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    monkeypatch.setattr("kohaku.webui.workspaces.get_webui_dir", lambda: tmp_path / "webui")

    payload = settings_payload()

    assert payload["advanced"]["webui_allow_local_service_access"] is False
    assert payload["advanced"]["allow_local_preview_access"] is False
    assert payload["advanced"]["webui_default_access_mode"] == "default"
    assert payload["advanced"]["private_service_protection_enabled"] is True
    assert payload["advanced"]["ssrf_whitelist_count"] == 1


def test_settings_payload_includes_exec_path_flags(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.tools.exec.path_prepend = "/venv/bin"
    config.tools.exec.path_append = "/usr/sbin"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    monkeypatch.setattr("kohaku.webui.workspaces.get_webui_dir", lambda: tmp_path / "webui")

    payload = settings_payload()

    assert payload["advanced"]["exec_path_prepend_set"] is True
    assert payload["advanced"]["exec_path_append_set"] is True


def test_update_web_search_settings_accepts_keenable_without_api_key(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.tools.web.search.provider = "brave"
    config.tools.web.search.api_key = "brave-key"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = update_web_search_settings({"provider": ["keenable"]})

    saved = load_config(config_path)
    assert saved.tools.web.search.provider == "keenable"
    assert saved.tools.web.search.api_key == ""
    option = next(item for item in payload["web_search"]["providers"] if item["name"] == "keenable")
    assert option["credential"] == "optional_api_key"


def test_update_web_search_settings_can_clear_optional_api_key(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.tools.web.search.provider = "keenable"
    config.tools.web.search.api_key = "keen-key"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    update_web_search_settings({"provider": ["keenable"], "api_key": [""]})

    saved = load_config(config_path)
    assert saved.tools.web.search.provider == "keenable"
    assert saved.tools.web.search.api_key == ""


def test_settings_payload_includes_effective_transcription_config(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.channels.transcription_provider = "openai"
    config.channels.transcription_language = "en"
    config.providers.openai.api_key = "sk-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()

    assert payload["transcription"]["enabled"] is True
    assert payload["transcription"]["provider"] == "openai"
    assert payload["transcription"]["provider_configured"] is True
    assert payload["transcription"]["model"] == "whisper-1"
    assert payload["transcription"]["language"] == "en"


def test_settings_payload_exposes_openrouter_transcription_provider(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.openrouter.api_key = "sk-or-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()

    providers = {provider["name"]: provider for provider in payload["transcription"]["providers"]}
    assert providers["openrouter"]["label"] == "OpenRouter"
    assert providers["openrouter"]["configured"] is True


def test_settings_payload_exposes_siliconflow_transcription_provider(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.siliconflow.api_key = "sf-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()

    providers = {provider["name"]: provider for provider in payload["transcription"]["providers"]}
    assert providers["siliconflow"]["label"] == "SiliconFlow"
    assert providers["siliconflow"]["configured"] is True
    assert providers["siliconflow"]["default_api_base"] == "https://api.siliconflow.cn/v1"


def test_settings_payload_exposes_xiaomi_mimo_transcription_provider(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.xiaomi_mimo.api_key = "mimo-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()

    providers = {provider["name"]: provider for provider in payload["transcription"]["providers"]}
    assert providers["xiaomi_mimo"]["label"] == "Xiaomi MIMO"
    assert providers["xiaomi_mimo"]["configured"] is True


def test_settings_payload_exposes_assemblyai_transcription_provider(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.transcription.provider = "assemblyai"
    config.providers.assemblyai.api_key = "aai-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()

    assert payload["transcription"]["provider"] == "assemblyai"
    assert payload["transcription"]["provider_configured"] is True
    providers = {provider["name"]: provider for provider in payload["transcription"]["providers"]}
    assert providers["assemblyai"]["label"] == "AssemblyAI"
    assert providers["assemblyai"]["configured"] is True
    assert providers["assemblyai"]["default_api_base"] == "https://api.assemblyai.com/v2"
    provider_rows = {provider["name"]: provider for provider in payload["providers"]}
    assert provider_rows["assemblyai"]["configured"] is True
    assert provider_rows["assemblyai"]["model_selectable"] is False


def test_model_configuration_rejects_transcription_only_provider(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.assemblyai.api_key = "aai-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    with pytest.raises(WebUISettingsError, match="does not support chat models"):
        create_model_configuration(
            {
                "label": ["Voice only"],
                "provider": ["assemblyai"],
                "model": ["universal-3-pro"],
            }
        )


def test_update_transcription_settings_writes_top_level_only(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.channels.transcription_provider = "openai"
    config.channels.transcription_language = "en"
    config.providers.groq.api_key = "gsk-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = update_transcription_settings(
        {
            "enabled": ["true"],
            "provider": ["groq"],
            "model": ["whisper-large-v3-turbo"],
            "language": ["ko"],
            "maxDurationSec": ["90"],
            "maxUploadMb": ["20"],
        }
    )

    saved = load_config(config_path)
    assert saved.channels.transcription_provider == "openai"
    assert saved.channels.transcription_language == "en"
    assert saved.transcription.enabled is True
    assert saved.transcription.provider == "groq"
    assert saved.transcription.model == "whisper-large-v3-turbo"
    assert saved.transcription.language == "ko"
    assert saved.transcription.max_duration_sec == 90
    assert saved.transcription.max_upload_mb == 20
    assert payload["transcription"]["provider"] == "groq"
    assert payload["transcription"]["provider_configured"] is True


def test_update_transcription_settings_accepts_openrouter(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.openrouter.api_key = "sk-or-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = update_transcription_settings(
        {
            "provider": ["openrouter"],
            "model": ["nvidia/parakeet-tdt-0.6b-v3"],
        }
    )

    saved = load_config(config_path)
    assert saved.transcription.provider == "openrouter"
    assert saved.transcription.model == "nvidia/parakeet-tdt-0.6b-v3"
    assert payload["transcription"]["provider"] == "openrouter"
    assert payload["transcription"]["provider_configured"] is True


def test_update_transcription_settings_accepts_xiaomi_mimo(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.xiaomi_mimo.api_key = "mimo-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = update_transcription_settings(
        {
            "provider": ["xiaomi_mimo"],
            "model": ["mimo-v2.5-asr"],
            "language": ["zh"],
        }
    )

    saved = load_config(config_path)
    assert saved.transcription.provider == "xiaomi_mimo"
    assert saved.transcription.model == "mimo-v2.5-asr"
    assert saved.transcription.language == "zh"
    assert payload["transcription"]["provider"] == "xiaomi_mimo"
    assert payload["transcription"]["provider_configured"] is True


def test_update_transcription_settings_accepts_assemblyai(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.assemblyai.api_key = "aai-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = update_transcription_settings(
        {
            "provider": ["assemblyai"],
            "model": ["universal-3-pro"],
        }
    )

    saved = load_config(config_path)
    assert saved.transcription.provider == "assemblyai"
    assert saved.transcription.model == "universal-3-pro"
    assert payload["transcription"]["provider"] == "assemblyai"
    assert payload["transcription"]["provider_configured"] is True


def test_update_transcription_settings_validates_language(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    with pytest.raises(WebUISettingsError, match="transcription language"):
        update_transcription_settings({"language": ["en-US"]})


def test_settings_payload_includes_token_usage_summary(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    get_llm_usage_store().record(
        LLMCallRecord(
            started_at_ms=int(time.time() * 1000),
            duration_ms=1,
            provider="openai",
            model="gpt-5",
            source="user",
            stream=False,
            finish_reason="stop",
            usage=LLMUsage.reported(input_tokens=10, output_tokens=5),
        )
    )

    payload = settings_payload()

    assert payload["usage"]["total_tokens_30d"] == 15
    assert payload["usage"]["total_tokens"] == 15
    assert payload["usage"]["peak_day_tokens"] == 15
    assert payload["usage"]["current_streak_days"] == 1
    assert payload["usage"]["longest_streak_days"] == 1
    assert payload["usage"]["active_days_30d"] == 1
    assert payload["usage"]["requests_30d"] == 1


def test_settings_usage_payload_returns_lightweight_token_usage(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    get_llm_usage_store().record(
        LLMCallRecord(
            started_at_ms=int(time.time() * 1000),
            duration_ms=1,
            provider="openai",
            model="gpt-5",
            source="user",
            stream=False,
            finish_reason="stop",
            usage=LLMUsage.reported(input_tokens=20, output_tokens=2),
        )
    )

    payload = settings_usage_payload()

    assert payload["total_tokens"] == 22
    assert payload["requests_30d"] == 1
    assert "agent" not in payload


def test_update_network_safety_settings_writes_local_service_flag(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    monkeypatch.setattr("kohaku.webui.workspaces.get_webui_dir", lambda: tmp_path / "webui")

    payload = update_network_safety_settings(
        {
            "webui_allow_local_service_access": ["false"],
            "webui_default_access_mode": ["full"],
        }
    )

    saved = load_config(config_path)
    saved_raw = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved.tools.webui_allow_local_service_access is False
    assert saved_raw["tools"]["webuiAllowLocalServiceAccess"] is False
    assert "allowLocalPreviewAccess" not in saved_raw["tools"]
    assert payload["advanced"]["webui_allow_local_service_access"] is False
    assert payload["advanced"]["webui_default_access_mode"] == "full"
    assert payload["requires_restart"] is True


def test_update_network_safety_settings_accepts_legacy_restricted_default_access(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    monkeypatch.setattr("kohaku.webui.workspaces.get_webui_dir", lambda: tmp_path / "webui")

    payload = update_network_safety_settings({"webui_default_access_mode": ["restricted"]})

    assert payload["advanced"]["webui_default_access_mode"] == "default"


def test_update_network_safety_settings_default_access_is_webui_only(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    before = config_path.read_text(encoding="utf-8")
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    monkeypatch.setattr("kohaku.webui.workspaces.get_webui_dir", lambda: tmp_path / "webui")

    payload = update_network_safety_settings({"webui_default_access_mode": ["full"]})

    saved = load_config(config_path)
    assert config_path.read_text(encoding="utf-8") == before
    assert saved.tools.restrict_to_workspace is False
    assert payload["advanced"]["webui_default_access_mode"] == "full"
    assert payload["requires_restart"] is False


def test_openai_codex_oauth_status_uses_available_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = type(
        "Token",
        (),
        {
            "access": "access-token",
            "refresh": "refresh-token",
                "expires_at_ms": 2_000_000_000_000,
            "account_id": "acct-codex",
        },
    )()
    monkeypatch.setattr(
        "kohaku.providers.codex_auth.get_codex_authority",
        lambda: SimpleNamespace(get_view_or_import=lambda: SimpleNamespace(token=token)),
    )

    status = _oauth_provider_status(find_by_name("openai_codex"))

    assert status["configured"] is True
    assert status["account"] is None


def test_openai_codex_oauth_status_uses_refreshable_expired_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = type(
        "Token",
        (),
        {
            "access": "access-token",
            "refresh": "refresh-token",
                "expires_at_ms": 1,
            "account_id": "acct-codex",
        },
    )()
    monkeypatch.setattr(
        "kohaku.providers.codex_auth.get_codex_authority",
        lambda: SimpleNamespace(get_view_or_import=lambda: SimpleNamespace(token=token)),
    )

    status = _oauth_provider_status(find_by_name("openai_codex"))

    assert status["configured"] is True
    assert status["expires_at"] == 1


def test_openai_codex_oauth_status_rejects_unavailable_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_load(_self):
        raise RuntimeError("refresh failed")

    monkeypatch.setattr(
        "kohaku.providers.codex_auth.get_codex_authority",
        lambda: SimpleNamespace(get_view_or_import=lambda: fake_load(None)),
    )

    status = _oauth_provider_status(find_by_name("openai_codex"))

    assert status["configured"] is False
    assert status["account"] is None


def test_xai_grok_status_accepts_refreshable_login(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = SimpleNamespace(
        access="access-token",
        refresh="refresh-token",
        expires=1,
        account_id="user@example.com",
    )
    monkeypatch.setattr(
        "kohaku.providers.xai_oauth.get_xai_oauth_login_status",
        lambda: token,
    )

    status = _oauth_provider_status(find_by_name("xai_grok"))

    assert status == {
        "configured": True,
        "account": "user@example.com",
        "expires_at": 1,
        "login_supported": True,
    }


def test_openai_codex_oauth_login_passes_configured_proxy(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    oauth_flows: WebUIOAuthFlowRegistry,
) -> None:
    proxy = "http://127.0.0.1:23458"
    config_path = tmp_path / "config.json"
    save_config(
        Config.model_validate({"providers": {"openaiCodex": {"proxy": "${CODEX_PROXY_TEST}"}}}),
        config_path,
    )
    monkeypatch.setenv("CODEX_PROXY_TEST", proxy)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    captured: dict[str, object] = {}

    class FakeFlow:
        authorization_url = "https://auth.openai.com/oauth/authorize?state=test"
        remaining_seconds = 600
        expired = False

        def cancel(self) -> None:
            captured["cancelled"] = True

    def fake_start(*, proxy=None, timeout_s=None, open_browser=None, owner=None):
        captured.update(
            proxy=proxy,
            timeout_s=timeout_s,
            open_browser=open_browser,
            owner=owner,
        )
        return FakeFlow()

    monkeypatch.setattr(
        "kohaku.providers.openai_codex_oauth.start_openai_codex_oauth_login",
        fake_start,
    )

    payload = login_oauth_provider(
        {"provider": ["openai-codex"]},
        oauth_flows=oauth_flows,
        config_path=config_path,
    )

    from kohaku.providers.oauth_credentials import CredentialOwner

    assert captured == {
        "proxy": proxy,
        "timeout_s": 600,
        "open_browser": True,
        "owner": CredentialOwner.from_config_path(config_path),
    }
    assert payload["status"] == "authorization_required"
    assert payload["provider"] == "openai_codex"
    assert payload["authorization_url"] == FakeFlow.authorization_url
    assert payload["completion_input"] == "callback_url"

    callbacks: list[str | None] = []

    def fake_complete(_flow, callback):
        callbacks.append(callback)
        if callback is None:
            return None
        return SimpleNamespace(access="access-token")

    monkeypatch.setattr(
        "kohaku.providers.openai_codex_oauth.complete_openai_codex_oauth_login",
        fake_complete,
    )
    monkeypatch.setattr(
        "kohaku.webui.settings_api.settings_payload",
        lambda **_kwargs: {"settings": "ready"},
    )

    pending = complete_oauth_provider(
        {"provider": ["openai-codex"], "flow_id": [payload["flow_id"]]},
        oauth_flows=oauth_flows,
        config_path=config_path,
    )
    completed = complete_oauth_provider(
        {"provider": ["openai-codex"], "flow_id": [payload["flow_id"]]},
        "http://localhost:1455/auth/callback?code=secret&state=test",
        oauth_flows=oauth_flows,
        config_path=config_path,
    )

    assert pending == {
        "status": "pending",
        "provider": "openai_codex",
        "flow_id": payload["flow_id"],
    }
    assert completed == {"settings": "ready"}
    assert callbacks == [
        None,
        "http://localhost:1455/auth/callback?code=secret&state=test",
    ]


def test_openai_codex_remote_login_uses_headless_dependency_mode(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    oauth_flows: WebUIOAuthFlowRegistry,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    captured: dict[str, object] = {}

    class FakeFlow:
        authorization_url = "https://auth.openai.com/oauth/authorize?state=test"
        remaining_seconds = 600
        expired = False

        def cancel(self) -> None:
            captured["cancelled"] = True

    def fake_start(**kwargs):
        captured.update(kwargs)
        return FakeFlow()

    monkeypatch.setattr(
        "kohaku.providers.openai_codex_oauth.start_openai_codex_oauth_login",
        fake_start,
    )

    try:
        payload = login_oauth_provider(
            {"provider": ["openai-codex"], "remote_browser": ["true"]},
            oauth_flows=oauth_flows,
        )
    finally:
        oauth_flows.clear("openai_codex")

    assert payload["completion_input"] == "callback_url"
    assert captured["open_browser"] is False
    assert captured["cancelled"] is True


def test_openai_codex_oauth_login_reports_missing_oauth_cli_kit(
    monkeypatch: pytest.MonkeyPatch,
    oauth_flows: WebUIOAuthFlowRegistry,
) -> None:
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "kohaku.providers.openai_codex_oauth":
            raise ImportError("missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(WebUISettingsError) as exc:
        login_oauth_provider(
            {"provider": ["openai-codex"]},
            oauth_flows=oauth_flows,
        )

    assert str(exc.value) == (
        "This Kohaku installation is missing the required oauth-cli-kit package. "
        "Reinstall or upgrade Kohaku using the same installation method."
    )


def test_github_copilot_oauth_login_reports_missing_oauth_cli_kit(
    monkeypatch: pytest.MonkeyPatch,
    oauth_flows: WebUIOAuthFlowRegistry,
) -> None:
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "kohaku.providers.github_copilot_provider":
            raise ImportError("missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(WebUISettingsError) as exc:
        login_oauth_provider(
            {"provider": ["github-copilot"]},
            oauth_flows=oauth_flows,
        )

    assert str(exc.value) == (
        "This Kohaku installation is missing the required oauth-cli-kit package. "
        "Reinstall or upgrade Kohaku using the same installation method."
    )


def test_xai_grok_login_starts_fresh_browser_flow_with_proxy(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    oauth_flows: WebUIOAuthFlowRegistry,
) -> None:
    proxy = "http://127.0.0.1:23458"
    config_path = tmp_path / "config.json"
    save_config(Config.model_validate({"providers": {"xaiGrok": {"proxy": proxy}}}), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    captured: dict[str, object] = {}

    class FakeFlow:
        authorization_url = "https://auth.x.ai/oauth2/authorize?state=test"
        remaining_seconds = 600
        expired = False

        def cancel(self) -> None:
            captured["cancelled"] = True

    def fake_start(*, proxy=None, timeout_s=None, owner=None):
        captured.update(proxy=proxy, timeout_s=timeout_s, owner=owner)
        return FakeFlow()

    monkeypatch.setattr("kohaku.providers.xai_oauth.start_xai_oauth_login", fake_start)

    payload = login_oauth_provider(
        {"provider": ["xai-grok"]},
        oauth_flows=oauth_flows,
    )

    assert captured["proxy"] == proxy
    assert captured["timeout_s"] == 600
    assert payload["status"] == "authorization_required"
    assert payload["provider"] == "xai_grok"
    assert payload["authorization_url"] == FakeFlow.authorization_url
    assert payload["completion_input"] == "authorization_code"
    assert payload["flow_id"]

    callbacks: list[str | None] = []

    def fake_complete(_flow, callback):
        callbacks.append(callback)
        if callback is None:
            return None
        return SimpleNamespace(access="access-token")

    monkeypatch.setattr(
        "kohaku.providers.xai_oauth.complete_xai_oauth_login",
        fake_complete,
    )
    monkeypatch.setattr(
        "kohaku.webui.settings_api.settings_payload",
        lambda **_kwargs: {"settings": "ready"},
    )

    pending = complete_oauth_provider(
        {"provider": ["xai-grok"], "flow_id": [payload["flow_id"]]},
        oauth_flows=oauth_flows,
    )
    completed = complete_oauth_provider(
        {"provider": ["xai-grok"], "flow_id": [payload["flow_id"]]},
        "secret",
        oauth_flows=oauth_flows,
    )

    assert pending == {
        "status": "pending",
        "provider": "xai_grok",
        "flow_id": payload["flow_id"],
    }
    assert completed == {"settings": "ready"}
    assert callbacks == [None, "secret"]


def test_xai_grok_login_reports_upstream_failure_as_bad_gateway(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    oauth_flows: WebUIOAuthFlowRegistry,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    failure = RuntimeError("Could not reach xAI sign-in: ConnectError.")

    def fake_start(**_kwargs):
        raise failure

    monkeypatch.setattr("kohaku.providers.xai_oauth.start_xai_oauth_login", fake_start)

    with pytest.raises(WebUISettingsError) as exc:
        login_oauth_provider(
            {"provider": ["xai-grok"]},
            oauth_flows=oauth_flows,
        )

    assert exc.value.status == 502
    assert str(exc.value) == ("xAI OAuth login failed: Could not reach xAI sign-in: ConnectError.")
    assert exc.value.__cause__ is failure


def test_xai_grok_logout_removes_token_through_shared_lock(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    oauth_flows: WebUIOAuthFlowRegistry,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    token_path = tmp_path / "auth" / "xai.json"
    token_path.parent.mkdir(parents=True)
    token_path.write_text("{}", encoding="utf-8")
    token_path.with_suffix(".lock").write_text("", encoding="utf-8")
    monkeypatch.setattr(
        "kohaku.providers.xai_oauth.get_xai_oauth_storage_path",
        lambda *_args, **_kwargs: token_path,
    )

    logout_oauth_provider(
        {"provider": ["xai-grok"]},
        oauth_flows=oauth_flows,
    )

    assert not token_path.exists()


def test_provider_models_payload_fetches_openai_compatible_models(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.deepseek.api_key = "sk-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    def fake_get(url: str, **kwargs):
        assert url == "https://api.deepseek.com/models"
        assert kwargs["headers"]["Authorization"] == "Bearer sk-test"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "deepseek-chat", "owned_by": "deepseek"},
                    {"id": "deepseek-reasoner", "context_window": 65536},
                ]
            },
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr("kohaku.webui.settings_api.httpx.get", fake_get)

    payload = provider_models_payload({"provider": ["deepseek"]})

    assert payload["status"] == "available"
    assert payload["catalog_kind"] == "official"
    assert payload["model_count"] == 2
    assert payload["models"][0]["id"] == "deepseek-chat"
    assert payload["models"][1]["context_window"] == 65536


@pytest.mark.parametrize("access_token", ["test-access-token", None])
def test_provider_catalog_uses_configured_proxy_headers(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    access_token: str | None,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    provider = config.providers.openai
    provider.display_name = "Team Model Proxy"
    provider.api_base = "https://proxy.example.test/v1"
    provider.api_type = "responses"
    provider.api_key = "${TEST_PROVIDER_KEY}"
    provider.extra_headers = {"cf-access-token": "${TEST_PROXY_ACCESS_TOKEN}"}
    save_config(config, config_path)
    original = config_path.read_bytes()
    monkeypatch.setenv("TEST_PROVIDER_KEY", "test-provider-key")
    if access_token is not None:
        monkeypatch.setenv("TEST_PROXY_ACCESS_TOKEN", access_token)
    else:
        monkeypatch.delenv("TEST_PROXY_ACCESS_TOKEN", raising=False)

    def fake_get(url: str, **kwargs):
        assert access_token is not None, "Do not dispatch with a missing configured header"
        assert url == "https://proxy.example.test/v1/models"
        assert kwargs["headers"]["Authorization"] == "Bearer test-provider-key"
        assert kwargs["headers"]["cf-access-token"] == access_token
        assert kwargs["follow_redirects"] is False
        return httpx.Response(
            200,
            json={"data": [{"id": "route/model-a"}, {"id": "route/model-b", "context_length": 1234}]},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr("kohaku.webui.settings_api.httpx.get", fake_get)
    payload = provider_models_payload({"provider": ["openai"]}, config_path=config_path)
    assert payload["label"] == "Team Model Proxy"
    assert payload["provider"] == "openai"
    if access_token is not None:
        assert payload["status"] == "available"
        assert [row["id"] for row in payload["models"]] == ["route/model-a", "route/model-b"]
        assert payload["models"][1]["context_window"] == 1234
        assert access_token not in json.dumps(payload)
    else:
        assert payload["status"] == "not_configured"
        assert payload["models"] == []
    settings = settings_payload(config_path=config_path)
    assert next(row for row in settings["providers"] if row["name"] == "openai")["label"] == (
        "Team Model Proxy"
    )
    assert config_path.read_bytes() == original


def test_provider_catalog_does_not_fall_back_from_unresolved_proxy_base(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.openai.api_base = "${TEST_PROXY_ENDPOINT}"
    config.providers.openai.api_key = "test-provider-key"
    config.providers.openai.extra_headers = {"cf-access-token": "test-access-token"}
    save_config(config, config_path)
    monkeypatch.delenv("TEST_PROXY_ENDPOINT", raising=False)

    def fake_get(_url: str, **_kwargs):
        pytest.fail("An unresolved configured endpoint must not send credentials to a fallback")

    monkeypatch.setattr("kohaku.webui.settings_api.httpx.get", fake_get)
    payload = provider_models_payload({"provider": ["openai"]}, config_path=config_path)
    assert payload["status"] == "missing_api_base"


def test_provider_catalog_does_not_return_sensitive_transport_errors(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.openai.api_key = "test-provider-key"
    save_config(config, config_path)

    def fake_get(_url: str, **_kwargs):
        raise httpx.LocalProtocolError("Illegal header value: secret-token")

    monkeypatch.setattr("kohaku.webui.settings_api.httpx.get", fake_get)
    payload = provider_models_payload({"provider": ["openai"]}, config_path=config_path)
    assert payload["status"] == "error"
    assert "secret-token" not in json.dumps(payload)


def test_settings_payload_lists_local_manager_and_commandcode_separately(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.local_manager.api_base = "http://127.0.0.1:8082/v1"
    setattr(
        config.providers,
        "commandcode",
        config.providers.custom.model_copy(
            update={
                "display_name": "CommandCode",
                "api_base": "https://api.commandcode.ai/provider/v1",
                "api_key": "commandcode-test-key",
            }
        ),
    )
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()
    providers = {row["name"]: row for row in payload["providers"]}

    assert providers["local_manager"]["label"] == "Local Inference Manager"
    assert providers["local_manager"]["model_catalog"] == "local"
    assert providers["local_manager"]["configured"] is True
    assert providers["commandcode"]["label"] == "CommandCode"
    assert providers["commandcode"]["model_catalog"] == "custom"
    assert providers["commandcode"]["configured"] is True


def test_settings_payload_exposes_effective_provider_policy(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.local_manager.api_base = "http://127.0.0.1:8082/v1"
    config.providers.vllm.request_accounting = "estimated_compat"
    config.providers.vllm.max_request_bytes = 1_048_576
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()
    providers = {row["name"]: row for row in payload["providers"]}

    assert providers["local_manager"]["policy"] == {
        "request_accounting": "estimated_compat",
        "max_request_bytes": 64 * 1024 * 1024,
        "supports_usage_anchor": True,
        "supports_source_summary": True,
        "overflow_detection": "compat_400",
        "image_pricing": "local_generic",
        "source": "preset",
    }
    assert providers["vllm"]["policy"] == {
        "request_accounting": "estimated_compat",
        "max_request_bytes": 1_048_576,
        "supports_usage_anchor": True,
        "supports_source_summary": True,
        "overflow_detection": "compat_400",
        "image_pricing": "auto",
        "source": "config",
    }
    assert providers["openai"]["policy"]["request_accounting"] == "strict"
    assert providers["openai"]["policy"]["max_request_bytes"] is None
    assert providers["openai"]["policy"]["source"] == "default"
    assert "api_key" not in providers["local_manager"]["policy"]


def test_local_manager_provider_uses_live_gateway_catalog(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.local_manager.api_base = "http://127.0.0.1:8082/v1"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    def fake_get(url: str, **kwargs):
        assert url == "http://127.0.0.1:8082/v1/models"
        assert "Authorization" not in kwargs["headers"]
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "id": "Qwen3.8-27B-UD-Q6_K_XL",
                        "name": "Qwen3.8 27B UD Q6 K XL",
                        "owned_by": "local-llm-console",
                        "context_length": 165888,
                    },
                    {
                        "id": "Qwen3.8-Flash-Next Gyro-M Abliterated (Strata)",
                        "name": "Qwen3.8-Flash-Next Gyro-M Abliterated (Strata)",
                        "owned_by": "local-llm-console",
                        "context_length": 262144,
                    },
                ],
            },
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr("kohaku.webui.settings_api.httpx.get", fake_get)

    payload = provider_models_payload({"provider": ["local_manager"]})

    assert payload["catalog_kind"] == "local"
    assert payload["status"] == "available"
    assert payload["model_count"] == 2
    restored = load_config(config_path)
    assert restored.providers.local_manager.api_base == "http://127.0.0.1:8082/v1"
    assert "localManager" in restored.providers.model_dump(by_alias=True)
    assert payload["models"] == [
        {
            "id": "Qwen3.8-27B-UD-Q6_K_XL",
            "label": "Qwen3.8 27B UD Q6 K XL",
            "owned_by": "local-llm-console",
            "context_window": 165888,
        },
        {
            "id": "Qwen3.8-Flash-Next Gyro-M Abliterated (Strata)",
            "label": None,
            "owned_by": "local-llm-console",
            "context_window": 262144,
        },
    ]


def test_provider_models_payload_returns_online_openai_codex_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "kohaku.providers.model_catalog.get_oauth_model_catalog",
        lambda *_args, **_kwargs: OAuthModelCatalogSnapshot(
            models=(
                ProviderModelSpec(
                    id="openai-codex/gpt-5.6-sol",
                    label="GPT-5.6-Sol",
                    description="Latest frontier agentic coding model.",
                    owned_by="OpenAI Codex",
                    context_window=272_000,
                    reasoning_efforts=("low", "medium", "high", "xhigh", "max", "ultra"),
                ),
            ),
            source="remote",
            fetched_at=123,
        ),
    )

    payload = provider_models_payload({"provider": ["openai_codex"]})

    assert payload["status"] == "available"
    assert payload["catalog_kind"] == "hybrid"
    assert payload["source"] == "remote"
    assert payload["model_count"] == 1
    assert payload["models"][0] == {
        "id": "openai-codex/gpt-5.6-sol",
        "label": "GPT-5.6-Sol",
        "description": "Latest frontier agentic coding model.",
        "owned_by": "OpenAI Codex",
        "context_window": 272000,
        "reasoning_efforts": ["low", "medium", "high", "xhigh", "max", "ultra"],
        "supports_backend_search": False,
    }


def test_provider_models_payload_returns_online_github_copilot_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "kohaku.providers.model_catalog.get_oauth_model_catalog",
        lambda *_args, **_kwargs: OAuthModelCatalogSnapshot(
            models=(
                ProviderModelSpec(
                    id="github-copilot/claude-sonnet",
                    label="Claude Sonnet",
                    owned_by="GitHub Copilot",
                    context_window=200_000,
                ),
            ),
            source="remote",
            fetched_at=123,
        ),
    )

    payload = provider_models_payload({"provider": ["github_copilot"]})

    assert payload["status"] == "available"
    assert payload["catalog_kind"] == "hybrid"
    assert payload["source"] == "remote"
    assert payload["models"][0]["id"] == "github-copilot/claude-sonnet"


def test_provider_models_payload_returns_online_xai_grok_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "kohaku.providers.model_catalog.get_oauth_model_catalog",
        lambda *_args, **_kwargs: OAuthModelCatalogSnapshot(
            models=(
                ProviderModelSpec(
                    id="xai-grok/grok-4.6",
                    label="Grok 4.6",
                    description="Latest frontier model",
                    owned_by="xAI",
                    context_window=500_000,
                    reasoning_efforts=("xhigh", "high", "medium", "low"),
                    supports_backend_search=True,
                ),
                ProviderModelSpec(
                    id="xai-grok/grok-4.5",
                    label="Grok 4.5",
                    owned_by="xAI",
                    context_window=500_000,
                    reasoning_efforts=("high", "medium", "low"),
                    supports_backend_search=True,
                ),
            ),
            source="remote",
            fetched_at=123,
        ),
    )

    payload = provider_models_payload({"provider": ["xai_grok"]})

    assert payload["status"] == "available"
    assert payload["catalog_kind"] == "hybrid"
    assert payload["source"] == "remote"
    assert payload["fetched_at"] == 123
    assert payload["models"] == [
        {
            "id": "xai-grok/grok-4.6",
            "label": "Grok 4.6",
            "description": "Latest frontier model",
            "owned_by": "xAI",
            "context_window": 500000,
            "reasoning_efforts": ["xhigh", "high", "medium", "low"],
            "supports_backend_search": True,
        },
        {
            "id": "xai-grok/grok-4.5",
            "label": "Grok 4.5",
            "description": None,
            "owned_by": "xAI",
            "context_window": 500000,
            "reasoning_efforts": ["high", "medium", "low"],
            "supports_backend_search": True,
        },
    ]


def test_provider_models_payload_fetches_dynamic_custom_provider_models(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(_dynamic_provider_config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    def fake_get(url: str, **kwargs):
        assert url == f"{DYNAMIC_PROVIDER_API_BASE}/models"
        assert "Authorization" not in kwargs["headers"]
        return httpx.Response(
            200,
            json={"data": [{"id": "custom-gpt", "owned_by": "example"}]},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr("kohaku.webui.settings_api.httpx.get", fake_get)

    payload = provider_models_payload({"provider": [DYNAMIC_PROVIDER_NAME]})

    assert payload["provider"] == DYNAMIC_PROVIDER_NAME
    assert payload["status"] == "available"
    assert payload["catalog_kind"] == "custom"
    assert payload["models"][0]["id"] == "custom-gpt"


@pytest.mark.parametrize(
    ("api_base", "expected_url"),
    [
        ("https://api.minimaxi.com/anthropic", "https://api.minimaxi.com/anthropic/v1/models"),
        ("https://api.minimaxi.com/anthropic/v1", "https://api.minimaxi.com/anthropic/v1/models"),
    ],
)
def test_provider_models_payload_fetches_minimax_anthropic_models(
    api_base: str,
    expected_url: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.minimax_anthropic.api_key = "sk-test"
    config.providers.minimax_anthropic.api_base = api_base
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    def fake_get(url: str, **kwargs):
        assert url == expected_url
        assert kwargs["headers"]["X-Api-Key"] == "sk-test"
        assert "Authorization" not in kwargs["headers"]
        return httpx.Response(
            200,
            json={"data": [{"id": "MiniMax-M2.7-highspeed"}]},
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr("kohaku.webui.settings_api.httpx.get", fake_get)

    payload = provider_models_payload({"provider": ["minimax_anthropic"]})

    assert payload["status"] == "available"
    assert payload["catalog_kind"] == "official"
    assert payload["models"] == [
        {
            "id": "MiniMax-M2.7-highspeed",
            "label": None,
            "owned_by": None,
            "context_window": None,
        }
    ]


def test_provider_models_payload_requires_gateway_key(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = provider_models_payload({"provider": ["openrouter"]})

    assert payload["status"] == "not_configured"
    assert payload["catalog_kind"] == "catalog"
    assert payload["models"] == []


def test_provider_models_payload_fetches_orcarouter_catalog(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.orcarouter.api_key = "sk-orca-test"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    def fake_get(url: str, **kwargs):
        assert url == "https://api.orcarouter.ai/v1/models"
        assert kwargs["headers"]["Authorization"] == "Bearer sk-orca-test"
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "orcarouter/auto", "owned_by": "orcarouter"},
                    {"id": "anthropic/claude-sonnet-4.6", "owned_by": "anthropic"},
                ]
            },
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr("kohaku.webui.settings_api.httpx.get", fake_get)

    payload = provider_models_payload({"provider": ["orcarouter"]})

    assert payload["status"] == "available"
    assert payload["catalog_kind"] == "catalog"
    assert [model["id"] for model in payload["models"]] == [
        "orcarouter/auto",
        "anthropic/claude-sonnet-4.6",
    ]


def test_model_catalog_kind_uses_provider_spec_metadata() -> None:
    assert _model_catalog_kind(find_by_name("skywork")) == "official"
    assert _model_catalog_kind(find_by_name("anthropic")) == "official"
    assert _model_catalog_kind(find_by_name("bedrock")) == "unsupported"
    assert _model_catalog_kind(find_by_name("azure_openai")) == "unsupported"
    assert _model_catalog_kind(find_by_name("openrouter")) == "catalog"
    assert _model_catalog_kind(find_by_name("orcarouter")) == "catalog"
    assert _model_catalog_kind(find_by_name("openai_codex")) == "hybrid"
    assert _model_catalog_kind(find_by_name("xai_grok")) == "hybrid"
    assert _model_catalog_kind(find_by_name("github_copilot")) == "hybrid"


def test_create_model_configuration_accepts_configured_oauth_provider(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)
    monkeypatch.setattr(
        "kohaku.webui.settings_api._oauth_provider_status",
        lambda spec: {
            "configured": spec.name == "openai_codex",
            "account": "acct-test",
            "expires_at": 123,
            "login_supported": True,
        },
    )

    payload = create_model_configuration(
        {
            "label": ["Codex"],
            "provider": ["openai_codex"],
            "model": ["openai-codex/gpt-5.6-sol"],
        }
    )

    assert payload["agent"]["model_preset"] == "codex"
    assert payload["created_model_preset"] == "codex"
    saved = load_config(config_path)
    assert saved.model_presets["codex"].provider == "openai_codex"


# ---------------------------------------------------------------------------
# Azure OpenAI: settings contract for static-key vs AAD (DefaultAzureCredential)
# ---------------------------------------------------------------------------


def test_settings_payload_azure_openai_with_api_key_is_configured(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Static-key mode: api_key + api_base both set -> configured."""
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.azure_openai.api_key = "k"
    config.providers.azure_openai.api_base = "https://r.openai.azure.com"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()
    azure = next(row for row in payload["providers"] if row["name"] == "azure_openai")

    assert azure["configured"] is True
    assert azure["api_key_required"] is False
    assert azure["auth_type"] == "api_key"
    assert azure["api_base"] == "https://r.openai.azure.com"


def test_settings_payload_azure_openai_aad_mode_is_configured(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AAD mode: only api_base set (no api_key) -> still configured."""
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.azure_openai.api_base = "https://r.openai.azure.com"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()
    azure = next(row for row in payload["providers"] if row["name"] == "azure_openai")

    assert azure["configured"] is True
    assert azure["api_key_required"] is False
    assert azure["api_base"] == "https://r.openai.azure.com"
    assert azure["api_key_hint"] is None


def test_settings_payload_azure_openai_missing_base_not_configured(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """api_key alone (no api_base) is NOT a working config -> not configured."""
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.azure_openai.api_key = "k"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = settings_payload()
    azure = next(row for row in payload["providers"] if row["name"] == "azure_openai")

    assert azure["configured"] is False


def test_create_model_configuration_accepts_azure_openai_aad_mode(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provider-validation accepts azure_openai with only api_base (AAD mode)."""
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.azure_openai.api_base = "https://r.openai.azure.com"
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = create_model_configuration(
        {
            "label": ["Azure AAD"],
            "provider": ["azure_openai"],
            "model": ["my-deployment"],
        }
    )

    assert payload["agent"]["model_preset"] == "azure-aad"
    assert payload["created_model_preset"] == "azure-aad"
    saved = load_config(config_path)
    assert saved.model_presets["azure-aad"].provider == "azure_openai"
    assert saved.model_presets["azure-aad"].model == "my-deployment"


def test_create_model_configuration_rejects_azure_openai_without_base(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """azure_openai without api_base must still be rejected as not configured."""
    config_path = tmp_path / "config.json"
    save_config(Config(), config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    with pytest.raises(WebUISettingsError, match="provider is not configured"):
        create_model_configuration(
            {
                "label": ["Azure"],
                "provider": ["azure_openai"],
                "model": ["my-deployment"],
            }
        )


def test_azure_openai_spec_no_longer_requires_api_key() -> None:
    """Contract guard: api_key is optional for azure_openai (AAD fallback)."""
    from kohaku.webui.settings_api import _provider_requires_api_key

    spec = find_by_name("azure_openai")
    assert spec is not None
    assert _provider_requires_api_key(spec) is False


def test_toggle_provider_model_persists_and_reuses_discovered_preset(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.local_manager.api_base = "http://127.0.0.1:8082/v1"
    config.model_presets["primary"] = ModelPresetConfig(
        model="profile-primary", provider="local_manager", max_tokens=2048, temperature=0.4,
    )
    config.agents.defaults.model_preset = "primary"
    save_config(config, config_path)
    query = {"provider": ["local_manager"], "model": ["profile-32k"]}

    enabled = toggle_provider_model(
        {**query, "enabled": ["true"], "label": ["Profile 32K"], "contextWindowTokens": ["32768"]},
        config_path=config_path,
    )
    assert enabled["model_call_order"] == ["primary", "Profile 32K"]
    discovered = next(preset for preset in enabled["model_presets"] if preset["name"] == "Profile 32K")
    assert discovered["provider"] == "local_manager"
    assert discovered["model"] == "profile-32k"
    assert discovered["context_window_tokens"] == 32768
    assert discovered["max_tokens"] == 2048
    assert discovered["temperature"] == 0.4

    disabled = toggle_provider_model({**query, "enabled": ["false"]}, config_path=config_path)
    assert disabled["model_call_order"] == ["primary"]
    assert discovered in disabled["model_presets"]

    reenabled = toggle_provider_model(
        {**query, "enabled": ["true"], "label": ["New label"], "context_window_tokens": ["65536"]},
        config_path=config_path,
    )
    assert reenabled["model_call_order"] == enabled["model_call_order"]
    assert reenabled["model_presets"] == enabled["model_presets"]
    assert load_config(config_path).agents.defaults.fallback_models == ["Profile 32K"]


@pytest.mark.parametrize(("saved_name", "expected"), [
    ("muse-glimmer-1-5-30b", "Muse Glimmer 1.5 30B"),
    ("Team Muse", "Team Muse"),
])
def test_reenable_provider_model_preserves_custom_names(tmp_path, saved_name, expected) -> None:
    path = tmp_path / "config.json"
    config = Config()
    config.providers.local_manager.api_base = "http://127.0.0.1:8082/v1"
    model = "Muse Glimmer 1.5 30B"
    config.model_presets = {
        "primary": ModelPresetConfig(model="primary", provider="local_manager"),
        saved_name: ModelPresetConfig(model=model, provider="local_manager"),
    }
    config.agents.defaults.model_preset = "primary"
    save_config(config, path)

    result = toggle_provider_model(
        {"provider": ["local_manager"], "model": [model], "label": [model], "enabled": ["true"]},
        config_path=path,
    )

    assert result["model_call_order"] == ["primary", expected]
    assert any(row["name"] == expected and row["model"] == model for row in result["model_presets"])


def test_toggle_provider_model_materializes_legacy_call_order(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.local_manager.api_base = "http://127.0.0.1:8082/v1"
    config.agents.defaults.model = "profile-primary"
    config.agents.defaults.provider = "local_manager"
    config.agents.defaults.fallback_models = [
        InlineFallbackConfig(model="profile-backup", provider="local_manager", temperature=0.8),
    ]
    save_config(config, config_path)

    result = toggle_provider_model(
        {"provider": ["local_manager"], "model": ["profile-32k"], "enabled": ["true"]},
        config_path=config_path,
    )

    assert result["model_call_order"] == ["profile-primary", "profile-backup", "profile-32k"]
    assert result["model_call_order_editable"]
    backup = next(preset for preset in result["model_presets"] if preset["name"] == "profile-backup")
    assert backup["temperature"] == 0.8


def test_toggle_provider_model_resolves_auto_matches_and_prefers_explicit_preset(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.openai.api_key = "key-test"
    config.model_presets = {
        "primary": ModelPresetConfig(model="gpt-4.1", provider="openai"),
        "inferred": ModelPresetConfig(model="openai/gpt-4o", provider="auto"),
        "explicit": ModelPresetConfig(model="openai/gpt-4o", provider="openai", temperature=0.7),
    }
    config.agents.defaults.model_preset = "primary"
    config.agents.defaults.fallback_models = ["inferred", "explicit"]
    save_config(config, config_path)
    query = {"provider": ["openai"], "model": ["openai/gpt-4o"]}

    enabled = toggle_provider_model({**query, "enabled": ["true"]}, config_path=config_path)
    assert enabled["model_call_order"] == ["primary", "inferred", "explicit"]

    disabled = toggle_provider_model({**query, "enabled": ["false"]}, config_path=config_path)
    assert disabled["model_call_order"] == ["primary"]
    assert disabled["model_presets"] == enabled["model_presets"]

    reenabled = toggle_provider_model({**query, "enabled": ["true"]}, config_path=config_path)
    assert reenabled["model_call_order"] == ["primary", "explicit"]
    assert reenabled["model_presets"] == enabled["model_presets"]


def test_toggle_provider_model_cannot_disable_last_enabled_model(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.local_manager.api_base = "http://127.0.0.1:8082/v1"
    config.model_presets["primary"] = ModelPresetConfig(
        model="profile-primary", provider="local_manager",
    )
    config.agents.defaults.model_preset = "primary"
    save_config(config, config_path)
    original = config_path.read_bytes()

    with pytest.raises(WebUISettingsError, match="at least one model must remain enabled") as error:
        toggle_provider_model(
            {"provider": ["local_manager"], "model": ["profile-primary"], "enabled": ["false"]},
            config_path=config_path,
        )

    assert error.value.status == 409
    assert config_path.read_bytes() == original


def test_auto_fallback_defaults_false_and_toggles_without_restart(tmp_path) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.providers.openai.api_key = "key-test"
    config.model_presets = {
        "primary": ModelPresetConfig(model="gpt-4.1", provider="openai"),
        "backup": ModelPresetConfig(model="gpt-4.1-mini", provider="openai"),
    }
    config.agents.defaults.model_preset = "primary"
    config.agents.defaults.fallback_models = ["backup"]
    save_config(config, config_path)

    initial = settings_payload(config_path=config_path)
    assert initial["agent"]["auto_fallback"] is False

    enabled = update_agent_settings({"auto_fallback": ["true"]}, config_path=config_path)
    assert enabled["agent"]["auto_fallback"] is True
    assert enabled["requires_restart"] is False
    saved = load_config(config_path)
    assert saved.agents.defaults.auto_fallback is True
    assert saved.agents.defaults.fallback_models == ["backup"]

    disabled = update_agent_settings({"autoFallback": ["false"]}, config_path=config_path)
    assert disabled["agent"]["auto_fallback"] is False
    assert disabled["requires_restart"] is False
    assert load_config(config_path).agents.defaults.auto_fallback is False

def test_update_model_configuration_auto_max_tokens_clears_explicit_cap(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.json"
    config = Config()
    config.model_presets["sol"] = ModelPresetConfig(model="openai/gpt-6.2", max_tokens=8192)
    save_config(config, config_path)
    monkeypatch.setattr("kohaku.config.loader._current_config_path", config_path)

    payload = update_model_configuration({"name": ["sol"], "max_tokens": ["auto"]})

    rows = {row["name"]: row for row in payload["model_presets"]}
    assert rows["sol"]["max_tokens"] is None
    assert load_config(config_path).model_presets["sol"].max_tokens is None

    update_model_configuration({"name": ["sol"], "max_tokens": ["16000"]})
    assert load_config(config_path).model_presets["sol"].max_tokens == 16000
