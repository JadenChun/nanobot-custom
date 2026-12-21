from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from kohaku.config.schema import Config
from kohaku.providers.factory import build_provider_snapshot
from kohaku.webui.settings_models import (
    model_settings_payload,
    update_agent_model_settings,
    update_provider_settings,
)


def _oauth_status(_spec: Any) -> dict[str, Any]:
    return {
        "configured": False,
        "account": None,
        "expires_at": None,
        "login_supported": True,
    }


def test_model_domain_owns_dto_and_config_updates() -> None:
    config = Config()
    config.providers.openrouter.api_key = "sk-before"

    agent_changed = update_agent_model_settings(
        config,
        {
            "model": ["openai/gpt-5.4"],
            "provider": ["openrouter"],
            "context_window_tokens": ["200000"],
        },
        oauth_status=_oauth_status,
    )
    provider_changed, restart_required = update_provider_settings(
        config,
        {
            "provider": ["openrouter"],
            "api_key": ["sk-after"],
        },
    )
    payload = model_settings_payload(config, oauth_status=_oauth_status)

    assert agent_changed is True
    assert provider_changed is True
    assert restart_required is False
    assert config.agents.defaults.model == "openai/gpt-5.4"
    assert config.agents.defaults.provider == "openrouter"
    assert config.agents.defaults.context_window_tokens == 200_000
    assert config.providers.openrouter.api_key == "sk-after"
    assert set(payload) == {
        "agent",
        "model_presets",
        "model_call_order",
        "model_call_order_editable",
        "model_configuration_migratable",
        "providers",
    }
    assert payload["agent"]["model"] == "openai/gpt-5.4"


def test_local_manager_presets_use_declared_gateway_efforts() -> None:
    declared: dict[str, object] = {
        "id": "Declared", "reasoning_efforts": ["medium", "HiGh", "LiTe"],
    }
    managed: dict[str, object] = {"id": "managed-model", "serving": {"configured": {"adapter": "local_manager"}}}
    native_efforts = ["off", "low", "high", "xhigh"]
    native = {"id": "Native", "reasoning_efforts": native_efforts, "default_reasoning_effort": "low"}
    invalid = {"id": "Invalid", "reasoning_efforts": native_efforts, "default_reasoning_effort": "medium"}

    class CatalogHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/v1/models":
                self.send_error(404)
                return
            body = json.dumps({"data": [declared, {"id": "Legacy"}, native, invalid, managed]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), CatalogHandler) as gateway:
        worker = threading.Thread(target=gateway.serve_forever, daemon=True)
        worker.start()
        try:
            config = Config.model_validate({
                "agents": {"defaults": {
                    "provider": "local_manager", "model": "Declared", "reasoningEffort": "legacy",
                }},
                "providers": {"localManager": {
                    "apiBase": f"http://127.0.0.1:{gateway.server_port}/v1", "apiKey": "local-test",
                }},
                "modelPresets": {
                    "Managed": {"provider": "local_manager", "model": "managed-model", "reasoningEffort": "medium"},
                    "Legacy": {"provider": "local_manager", "model": "Legacy", "reasoningEffort": "legacy"},
                    "Native": {"provider": "local_manager", "model": "Native", "reasoningEffort": "high"},
                    "Invalid": {"provider": "local_manager", "model": "Invalid"},
                },
            })
            payload = model_settings_payload(config, oauth_status=_oauth_status)
            managed["reasoning_efforts"] = ["low", "medium", "high"]
            del declared["reasoning_efforts"]
            fallback = model_settings_payload(config, oauth_status=_oauth_status)
        finally:
            gateway.shutdown()
            worker.join()

    presets = {preset["model"]: preset for preset in payload["model_presets"]}
    assert presets["managed-model"]["reasoning_effort_values"] == [""]
    assert presets["managed-model"]["effective_reasoning_effort"] is None
    refreshed = next(row for row in fallback["model_presets"] if row["model"] == "managed-model")
    assert refreshed["reasoning_effort_values"] == ["", "low", "medium", "high"]
    assert refreshed["effective_reasoning_effort"] == "medium"
    assert presets["Declared"]["reasoning_effort_values"] == ["", "medium", "HiGh", "LiTe"]
    assert presets["Declared"]["reasoning_effort"] is None
    assert "default_reasoning_effort" not in presets["Declared"]
    assert presets["Native"]["reasoning_effort_values"] == ["", "off", "low", "high", "xhigh"]
    assert presets["Native"]["default_reasoning_effort"] == "low"
    assert presets["Native"]["reasoning_effort"] == "high"
    assert "default_reasoning_effort" not in presets["Invalid"]
    assert payload["agent"]["reasoning_effort"] is None
    assert presets["Legacy"]["reasoning_effort_values"] == ["", "low", "medium", "high"]
    assert presets["Legacy"]["reasoning_effort"] == "legacy"
    assert fallback["model_presets"][0]["reasoning_effort_values"] == ["", "low", "medium", "high"]
    assert fallback["model_presets"][0]["reasoning_effort"] == "legacy"


@pytest.mark.parametrize(("provider", "model", "expected"), [
    ("local_manager", "Unset-Catalog-Effort", "low"),
    ("mistral", "magistral-medium-latest", None),
])
async def test_unset_model_preset_sends_lowest_selectable_effort(
    provider: str, model: str, expected: str | None,
) -> None:
    requests: list[dict[str, Any]] = []

    class ModelHandler(BaseHTTPRequestHandler):
        def _reply(self, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path != "/v1/models":
                self.send_error(404)
                return
            self._reply({"data": [{
                "id": model,
                "reasoning_efforts": ["low", "medium", "high"],
                "default_reasoning_effort": "high",
            }]})

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self._reply({
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }],
            })

    with ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler) as gateway:
        worker = threading.Thread(target=gateway.serve_forever, daemon=True)
        worker.start()
        try:
            config = Config.model_validate({
                "providers": {provider: {
                    "apiBase": f"http://127.0.0.1:{gateway.server_port}/v1", "apiKey": "local-test",
                }},
                "modelPresets": {"named": {"provider": provider, "model": model}},
            })
            snapshot = build_provider_snapshot(config, preset_name="named")
            assert snapshot.generation is not None
            reply = await snapshot.provider.chat_with_retry(
                [{"role": "user", "content": "Hello"}],
                model=snapshot.model,
                reasoning_effort=snapshot.generation.reasoning_effort,
            )
            payload = model_settings_payload(config, oauth_status=_oauth_status)
        finally:
            gateway.shutdown()
            worker.join()

    assert len(requests) == 1
    assert reply.content == "ok"
    if expected is None:
        assert "reasoning_effort" not in requests[0]
    else:
        assert requests[0]["reasoning_effort"] == expected
    preset = next(preset for preset in payload["model_presets"] if preset["name"] == "named")
    assert preset["effective_reasoning_effort"] == expected
