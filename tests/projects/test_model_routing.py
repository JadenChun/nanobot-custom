"""Tests for SuperAgent model routing config, locality disclosure, lifetimes, and Settings API."""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from websockets.datastructures import Headers

from kohaku.bus.queue import MessageBus
from kohaku.channels.websocket.runtime import WebSocketConfig
from kohaku.config.loader import load_config, save_config
from kohaku.config.schema import Config, ModelPresetConfig, ProviderConfig, ProvidersConfig
from kohaku.projects.model_routing import (
    ModelRoutingError,
    apply_session_default_preference,
    recheck_model_choice,
    resolve_preset_spec,
    resolve_routing_choice,
    superagent_model_routing_payload,
)
from kohaku.remote.edge import AccessIdentity
from kohaku.remote.operations import load_registry, mobile_mutation_allowed
from kohaku.remote.protocol import MutationEnvelope, MutationMode, stable_operation_digest
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.manager import SessionManager, SessionWriteConflict
from kohaku.session.next_turn_preferences import read_preferences, update_preferences
from kohaku.session.runtime_authority import DurableSessionAuthority
from kohaku.session.turn_writer import SourceTurnWriter
from kohaku.webui import settings_api
from kohaku.webui.gateway_services import build_gateway_services


@dataclass
class _HttpRequest:
    path: str
    headers: Headers
    method: str = "GET"
    body: bytes = b""


def _build_test_config(tmp_path: Path) -> Config:
    return Config(
        agents={
            "defaults": {
                "workspace": str(tmp_path / "workspace"),
                "model": "openai/gpt-4o",
                "provider": "openai",
            }
        },
        providers=ProvidersConfig(
            openai=ProviderConfig(api_key="sk-openai-test"),
            anthropic=ProviderConfig(api_key="sk-ant-test"),
            lm_studio=ProviderConfig(api_base="http://127.0.0.1:1234/v1"),
        ),
        model_presets={
            "deep": ModelPresetConfig(
                model="anthropic/claude-opus-4-6",
                provider="anthropic",
                reasoning_effort="high",
            ),
            "strata": ModelPresetConfig(
                model="qwen2.5-32b",
                provider="lm_studio",
            ),
            "unknown_auto": ModelPresetConfig(
                model="some-unconfigured-model",
                provider="auto",
            ),
        },
        superagent={
            "modelRouting": {
                "mainAssistant": "default",
                "roleDefaults": {
                    "planning": {
                        "preset": "deep",
                        "reasoningEffort": "high",
                        "description": "Architecture and multi-step planning",
                    },
                    "writing": {
                        "preset": "strata",
                        "reasoningEffort": None,
                        "description": "Drafting and editing",
                    },
                },
            }
        },
    )


@pytest.mark.parametrize("action", ["read", "provider_update", "model_update", "model_toggle"])
def test_full_settings_responses_include_model_routing(tmp_path: Path, action: str) -> None:
    config_path = tmp_path / "config.json"
    save_config(_build_test_config(tmp_path), config_path)

    if action == "provider_update":
        payload = settings_api.update_provider_settings(
            {"provider": ["openai"], "apiKey": ["updated-test-key"]},
            config_path=config_path,
        )
    elif action == "model_update":
        payload = settings_api.update_model_configuration(
            {"name": ["deep"], "reasoningEffort": ["medium"]},
            config_path=config_path,
        )
    elif action == "model_toggle":
        payload = settings_api.toggle_provider_model(
            {"provider": ["openai"], "model": ["gpt-4o-mini"], "enabled": ["true"]},
            config_path=config_path,
        )
    else:
        payload = settings_api.settings_payload(config_path=config_path)

    assert payload["superagent_model_routing"] == superagent_model_routing_payload(
        load_config(config_path)
    )


def test_config_schema_aliases_and_load_validation(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)
    assert cfg.superagent.model_routing.main_assistant == "default"
    assert cfg.superagent.model_routing.role_defaults["planning"].preset == "deep"
    assert cfg.superagent.model_routing.role_defaults["planning"].reasoning_effort == "high"
    assert cfg.superagent.model_routing.role_defaults["writing"].preset == "strata"

    dumped = cfg.model_dump(by_alias=True)
    assert dumped["superagent"]["modelRouting"]["mainAssistant"] == "default"
    assert dumped["superagent"]["modelRouting"]["roleDefaults"]["planning"]["reasoningEffort"] == "high"

    # Unknown preset in mainAssistant fails at config load time
    with pytest.raises(ValidationError):
        Config(superagent={"modelRouting": {"mainAssistant": "missing_preset"}})

    # Unknown preset in roleDefaults fails at config load time
    with pytest.raises(ValidationError):
        Config(
            superagent={
                "modelRouting": {
                    "roleDefaults": {"planning": {"preset": "missing_preset"}}
                }
            }
        )

    # Invalid role slug fails at config load time
    with pytest.raises(ValidationError):
        Config(
            superagent={
                "modelRouting": {
                    "roleDefaults": {"Planning!": {"preset": "default"}}
                }
            }
        )

    # Duplicate camel/snake keys rejected
    with pytest.raises(ValidationError):
        Config(
            superagent={
                "modelRouting": {"mainAssistant": "default", "main_assistant": "default"}
            }
        )


def test_locality_computed_from_actual_endpoint_not_labels(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)

    default_spec = resolve_preset_spec(cfg, "default")
    assert default_spec.provider == "openai"
    assert default_spec.locality == "cloud"
    assert default_spec.config_fingerprint.startswith("sha256:")

    local_spec = resolve_preset_spec(cfg, "strata")
    assert local_spec.provider == "lm_studio"
    assert local_spec.locality == "local"

    unconfigured_cfg = Config()
    unknown_spec = resolve_preset_spec(unconfigured_cfg, "default")
    assert unknown_spec.locality == "unknown"

    # Even if a preset is named "local_strata" or assigned to a local-named provider,
    # a remote HTTPS api_base resolves to "cloud", never trusting labels.
    remote_cfg = Config(
        providers=ProvidersConfig(
            lm_studio=ProviderConfig(api_base="https://remote-gpu.example.com/v1"),
        ),
        model_presets={
            "local_named_remote": ModelPresetConfig(
                model="qwen2.5-32b",
                provider="lm_studio",
            )
        },
    )
    remote_spec = resolve_preset_spec(remote_cfg, "local_named_remote")
    assert remote_spec.locality == "cloud"

    choice = resolve_routing_choice(
        cfg,
        preset_name="default",
        requested_locality="local",
    )
    assert choice.matches_requested_locality is False
    assert "Cloud (openai / openai/gpt-4o)" in choice.locality_disclosure


def test_routing_validation_and_steering_rejection(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)

    with pytest.raises(ModelRoutingError) as missing_exc:
        resolve_routing_choice(cfg, preset_name="nonexistent")
    assert missing_exc.value.error_code == "invalid_preset"

    with pytest.raises(ModelRoutingError) as effort_exc:
        resolve_routing_choice(cfg, preset_name="default", reasoning_effort="turbo")
    assert effort_exc.value.error_code == "invalid_reasoning_effort"

    # Steering cannot change running model or reasoning effort
    with pytest.raises(ModelRoutingError) as steer_exc:
        resolve_routing_choice(
            cfg,
            preset_name="deep",
            mode="steer_active",
            active_session_preset="strata",
            active_session_model="qwen2.5-32b",
        )
    assert steer_exc.value.error_code == "steering_model_change_disallowed"

    # Steering with same active model succeeds
    same_steer = resolve_routing_choice(
        cfg,
        preset_name="strata",
        mode="steer_active",
        active_session_preset="strata",
        active_session_model="qwen2.5-32b",
    )
    assert same_steer.preset == "strata"
    assert same_steer.locality == "local"


def test_default_routing_follows_selected_primary_preset(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)
    # No named primary: ``default`` keeps using the legacy agents.defaults fields.
    legacy = resolve_routing_choice(cfg)
    assert (legacy.preset, legacy.model) == ("default", "openai/gpt-4o")

    cfg.agents.defaults.model_preset = "deep"

    # Main assistant and roles routed to ``default`` use the selected primary preset,
    # by its concrete name, so launched sessions run the model that was checked.
    main = resolve_routing_choice(cfg)
    assert (main.preset, main.model) == ("deep", "anthropic/claude-opus-4-6")
    role = resolve_routing_choice(cfg, role="coding")
    assert (role.preset, role.model) == ("deep", "anthropic/claude-opus-4-6")
    assert recheck_model_choice(cfg, main).ok is True

    # Steering a primary-model session with the ``default`` alias is not a model change.
    steer = resolve_routing_choice(
        cfg,
        preset_name="default",
        mode="steer_active",
        active_session_preset=None,
        active_session_model="anthropic/claude-opus-4-6",
    )
    assert steer.preset == "deep"

    payload = superagent_model_routing_payload(cfg)
    default_entry = next(p for p in payload["available_presets"] if p["name"] == "default")
    assert default_entry["model"] == "anthropic/claude-opus-4-6"
    assert [p["name"] for p in payload["available_presets"]].count("deep") == 1
    assert payload["role_defaults"]["coding"]["model"] == "anthropic/claude-opus-4-6"


def test_recheck_model_choice_flags_drift_remapping_and_locality_mismatch(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)
    recorded = resolve_routing_choice(cfg, preset_name="strata", scope="this_action")
    assert recheck_model_choice(cfg, recorded, requested_locality="local").ok is True

    # Remap preset to a cloud model/endpoint
    cfg.providers.lm_studio.api_base = "https://cloud-proxy.example.com/v1"
    cfg.model_presets["strata"].model = "openai/gpt-4o"
    recheck = recheck_model_choice(cfg, recorded, requested_locality="local")
    assert recheck.ok is False
    assert recheck.needs_review is True
    assert "preset_remapped" in recheck.reasons
    assert "locality_mismatch" in recheck.reasons

    # Remove preset completely
    del cfg.model_presets["strata"]
    removed_recheck = recheck_model_choice(cfg, recorded)
    assert removed_recheck.ok is False
    assert removed_recheck.reasons == ["preset_unavailable"]


async def test_choice_lifetimes_session_default_preserves_newer_direct_choice(tmp_path: Path) -> None:
    cfg = _build_test_config(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    lease = await DurableSessionAuthority(workspace, sessions_root=tmp_path / "sessions").acquire()
    try:
        sessions = lease.manager
        session_key = "websocket:drafting"
        assert sessions.upsert_session_metadata(session_key, {"webui": True}, create_if_absent=True)
        backend = sessions._jsonl_store  # pyright: ignore[reportPrivateUsage]

        # First direct choice written at revision 1
        first = update_preferences(backend, session_key, {"model_preset": "strata"})
        assert first is not None
        assert first.revision == 1

        # Newer direct user choice updates to "deep" at revision 2
        newer = update_preferences(
            backend,
            session_key,
            {"model_preset": "deep", "reasoning_effort": "high"},
            expected_revision=1,
        )
        assert newer is not None
        assert newer.revision == 2

        # Stale session_default promotion against revision 1 cannot overwrite newer direct choice
        with pytest.raises(SessionWriteConflict):
            apply_session_default_preference(
                backend,
                session_key,
                cfg,
                preset_name="default",
                expected_revision=1,
            )

        # preserve_newer_direct=True without expected_revision also preserves newer direct choice
        preserved = apply_session_default_preference(
            backend,
            session_key,
            cfg,
            preset_name="default",
            preserve_newer_direct=True,
        )
        assert preserved is not None
        assert preserved.get("model_preset") == "deep"
        assert read_preferences(backend, session_key).get("model_preset") == "deep"  # type: ignore[union-attr]
    finally:
        assert lease.close is not None
        await lease.close()


async def test_settings_http_ws_and_mobile_model_routing_updates(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    config_path = tmp_path / "config.json"
    cfg = _build_test_config(tmp_path)
    save_config(cfg, config_path)

    lease = await DurableSessionAuthority(
        workspace, sessions_root=tmp_path / "sessions"
    ).acquire()
    try:
        sessions: SessionManager = lease.manager
        existing_key = "websocket:existing-worker"
        sessions.upsert_session_metadata(
            existing_key,
            {"webui": True, "model_preset": "strata"},
            create_if_absent=True,
        )
        backend = sessions._jsonl_store  # pyright: ignore[reportPrivateUsage]
        async with acquire_execution(backend, existing_key, run_id="run-1") as owner:
            writer = SourceTurnWriter(backend.source, owner, run_id="run-1")
            writer.begin_root_turn(turn_id="turn-1")
            writer.append_message({"role": "user", "content": "Draft section"})
            writer.append_message({"role": "assistant", "content": "Done"})
            writer.settle_root_turn("completed", turn_id="turn-1")

        services = build_gateway_services(
            config=WebSocketConfig(host="127.0.0.1", token="secret-token"),
            bus=MessageBus(),
            session_manager=sessions,
            workspace_path=workspace,
            default_restrict_to_workspace=True,
            config_path=config_path,
            runtime_model_name=lambda: "openai/gpt-4o",
            runtime_surface="browser",
            runtime_capabilities_overrides={},
        )
        token = services.tokens.issue_api_token(300)
        headers = Headers(
            {
                "Host": "127.0.0.1:8765",
                "Origin": "http://127.0.0.1:8765",
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            }
        )

        # GET /api/settings includes superagent_model_routing
        get_resp = await services.http.dispatch(
            None, _HttpRequest(path="/api/settings", headers=headers, method="GET")
        )
        assert get_resp is not None and get_resp.status_code == 200
        settings_body = json.loads(get_resp.body)
        assert "superagent_model_routing" in settings_body
        routing = settings_body["superagent_model_routing"]
        assert routing["main_assistant"] == "default"
        assert routing["main_assistant_locality"] == "cloud"
        assert routing["role_defaults"]["planning"]["preset"] == "deep"
        assert routing["role_defaults"]["writing"]["locality"] == "local"
        assert any(p["name"] == "strata" and p["locality"] == "local" for p in routing["available_presets"])

        compressed_resp = await services.http.dispatch(
            None,
            _HttpRequest(
                path="/api/settings",
                headers=Headers([*headers.raw_items(), ("Accept-Encoding", "gzip")]),
            ),
        )
        assert compressed_resp is not None and compressed_resp.status_code == 200
        assert compressed_resp.headers["Content-Encoding"] == "gzip"
        assert json.loads(gzip.decompress(compressed_resp.body))["superagent_model_routing"] == routing

        # Reject GET on mutation endpoint
        bad_get = await services.http.dispatch(
            None,
            _HttpRequest(
                path="/api/settings/superagent/model-routing",
                headers=headers,
                method="GET",
            ),
        )
        assert bad_get is not None and bad_get.status_code == 405

        # Reject unknown preset with 400 invalid_preset
        bad_preset = await services.http.dispatch(
            None,
            _HttpRequest(
                path="/api/settings/superagent/model-routing",
                headers=headers,
                method="POST",
                body=json.dumps({"main_assistant": "no_such_preset"}).encode("utf-8"),
            ),
        )
        assert bad_preset is not None and bad_preset.status_code == 400
        assert json.loads(bad_preset.body)["error"] == "invalid_preset"

        # Reject unsupported reasoning effort with 400 invalid_reasoning_effort
        bad_effort = await services.http.dispatch(
            None,
            _HttpRequest(
                path="/api/settings/superagent/model-routing",
                headers=headers,
                method="POST",
                body=json.dumps(
                    {
                        "role_defaults": {
                            "coding": {"preset": "default", "reasoning_effort": "turbo"}
                        }
                    }
                ).encode("utf-8"),
            ),
        )
        assert bad_effort is not None and bad_effort.status_code == 400
        assert json.loads(bad_effort.body)["error"] == "invalid_reasoning_effort"

        # Valid HTTP POST update persists to config.json and leaves existing sessions untouched
        ok_post = await services.http.dispatch(
            None,
            _HttpRequest(
                path="/api/settings/superagent/model-routing",
                headers=headers,
                method="POST",
                body=json.dumps(
                    {
                        "main_assistant": "strata",
                        "role_defaults": {
                            "coding": {
                                "preset": "deep",
                                "reasoning_effort": "medium",
                                "description": "Implementation",
                            }
                        },
                    }
                ).encode("utf-8"),
            ),
        )
        assert ok_post is not None and ok_post.status_code == 200
        updated = json.loads(ok_post.body)
        assert updated["main_assistant"] == "strata"
        assert updated["main_assistant_locality"] == "local"
        assert updated["role_defaults"]["coding"]["preset"] == "deep"
        assert updated["role_defaults"]["coding"]["reasoning_effort"] == "medium"

        reloaded = load_config(config_path)
        assert reloaded.superagent.model_routing.main_assistant == "strata"
        assert reloaded.superagent.model_routing.role_defaults["coding"].preset == "deep"

        # Existing session's model_preset remains unchanged
        existing_meta = sessions.read_session_metadata(existing_key)
        assert existing_meta is not None
        assert existing_meta["metadata"]["model_preset"] == "strata"

        # WebSocket webui_request path works too
        ws_conn = SimpleNamespace(
            request=SimpleNamespace(
                headers=Headers({"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"})
            )
        )
        ws_resp = await services.http.dispatch_webui_mutation(
            ws_conn,
            "settings.superagent.model_routing.update",
            {"main_assistant": "default"},
        )
        assert ws_resp.status_code == 200
        assert json.loads(ws_resp.body)["main_assistant"] == "default"

        provider_resp = await services.http.dispatch_webui_mutation(
            ws_conn,
            "settings.provider.update",
            {"provider": "openai", "apiKey": "updated-test-key"},
        )
        assert provider_resp.status_code == 200
        assert json.loads(provider_resp.body)["superagent_model_routing"] == (
            superagent_model_routing_payload(load_config(config_path))
        )

        # Mobile contract + owner mutation envelope check
        registry = load_registry()
        spec = registry.by_id("settings.superagent.model_routing.update")
        assert spec is not None and spec.scope == "owner" and spec.replay == "submit"
        assert mobile_mutation_allowed(("owner", "chat.write"), "settings.superagent.model_routing.update")
        assert not mobile_mutation_allowed(("chat.read", "chat.write"), "settings.superagent.model_routing.update")

        non_owner = AccessIdentity(
            installation_id="device-inst-1",
            scopes=("chat.read", "chat.write"),
            expires_at=9999999999.0,
            generation=1,
            origin="https://mobile.tail1234.ts.net",
        )
        owner_id = AccessIdentity(
            installation_id="owner-inst-1",
            scopes=("owner", "chat.read", "chat.write"),
            expires_at=9999999999.0,
            generation=1,
            origin="https://mobile.tail1234.ts.net",
        )
        env_payload = {"main_assistant": "strata"}
        env = MutationEnvelope(
            request_id="req-mr-1",
            installation_id="owner-inst-1",
            principal="owner",
            action="settings.superagent.model_routing.update",
            digest=stable_operation_digest("owner", "settings.superagent.model_routing.update", env_payload),
            gateway_generation=1,
            epoch=1,
            mode=MutationMode.SUBMIT,
            payload=env_payload,
        )
        denied_mobile = await services.http.mobile_projects_mutation(non_owner, env)
        assert denied_mobile["status_code"] == 403
        ok_mobile = await services.http.mobile_projects_mutation(owner_id, env)
        assert ok_mobile["status_code"] == 200
        assert ok_mobile["main_assistant"] == "strata"
    finally:
        assert lease.close is not None
        await lease.close()
