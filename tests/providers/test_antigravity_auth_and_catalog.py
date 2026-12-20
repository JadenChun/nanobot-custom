"""Unit tests for Antigravity auth status, model parsing, factory, and settings wiring."""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from kohaku.config.schema import Config, ModelPresetConfig
from kohaku.projects.projection import resolve_model_locality_from_config
from kohaku.providers import antigravity_auth
from kohaku.providers.antigravity_provider import AntigravityACPProvider
from kohaku.providers.factory import make_provider
from kohaku.providers.registry import find_by_name
from kohaku.webui.settings_models import (
    _provider_settings_row,
    complete_oauth_provider,
    login_oauth_provider,
    logout_oauth_provider,
    oauth_provider_status,
)
from kohaku.webui.settings_services import WebUIOAuthFlowRegistry


def test_split_antigravity_model():
    assert antigravity_auth.split_antigravity_model("antigravity/gemini-4-neon-high") == (
        "gemini-4-neon",
        "high",
    )
    assert antigravity_auth.split_antigravity_model("claude-opus-5-5-medium") == (
        "claude-opus-5-5",
        "medium",
    )
    assert antigravity_auth.split_antigravity_model("antigravity/gemini-4-neon") == (
        "gemini-4-neon",
        None,
    )


def test_parse_agy_models_output_groups_efforts_and_preserves_aliases():
    sample = (
        "\x1b[2K\r⠋ Fetching available models...\r⠙ Fetching available models...\n"
        "gemini-4-neon-high            Gemini Neon (High)\n"
        "gemini-4-neon-xhigh           Gemini Neon (XHigh)\n"
        "gemini-4-neon-medium          Gemini Neon (Medium)\n"
        "gemini-4-neon-low             Gemini Neon (Low)\n"
        "claude-opus-5-5-high          Claude Opus 5.5 (High)\n"
        "claude-opus-5-5-low           Claude Opus 5.5 (Low)\n"
    )
    models = antigravity_auth.parse_agy_models_output(sample)
    assert [m.id for m in models] == [
        "antigravity/gemini-4-neon",
        "antigravity/claude-opus-5-5",
    ]
    neon, opus = models
    assert neon.label == "Gemini Neon"
    assert neon.reasoning_efforts == ("low", "medium", "high", "xhigh")
    assert neon.context_window == 1_048_576
    assert "gemini-4-neon-high" in neon.aliases
    assert "antigravity/gemini-4-neon-xhigh" in neon.aliases
    assert opus.label == "Claude Opus 5.5"
    assert opus.reasoning_efforts == ("low", "high")
    assert opus.context_window == 200_000


def test_get_antigravity_auth_status_states(monkeypatch: pytest.MonkeyPatch):
    # CLI missing
    monkeypatch.setattr(antigravity_auth, "find_agy_binary", lambda _path=None: None)
    missing = antigravity_auth.get_antigravity_auth_status()
    assert missing.installed is False
    assert missing.configured is False
    assert missing.detail is not None and "install.sh" in missing.detail

    # CLI installed, signed out
    monkeypatch.setattr(antigravity_auth, "find_agy_binary", lambda _path=None: "/usr/bin/agy")
    monkeypatch.setattr(
        antigravity_auth.subprocess,
        "run",
        lambda *_args, **_kw: subprocess.CompletedProcess(
            ["/usr/bin/agy", "login", "--status"], 1, stdout="Not signed in.\n", stderr=""
        ),
    )
    signed_out = antigravity_auth.get_antigravity_auth_status()
    assert signed_out.installed is True
    assert signed_out.configured is False
    assert signed_out.account is None

    # CLI installed, signed in
    monkeypatch.setattr(
        antigravity_auth.subprocess,
        "run",
        lambda *_args, **_kw: subprocess.CompletedProcess(
            ["/usr/bin/agy", "login", "--status"],
            0,
            stdout="Signed in as owner@example.com (Google OAuth).\n",
            stderr="",
        ),
    )
    connected = antigravity_auth.get_antigravity_auth_status()
    assert connected.installed is True
    assert connected.configured is True
    assert connected.account == "owner@example.com"
    assert connected.detail is None


def test_factory_and_locality_for_antigravity():
    spec = find_by_name("antigravity")
    assert spec is not None
    assert spec.is_oauth is True
    assert spec.backend == "antigravity_acp"

    cfg = Config(
        model_presets={
            "agy-pro": ModelPresetConfig(
                model="antigravity/gemini-4-neon",
                provider="antigravity",
            )
        }
    )
    provider = make_provider(cfg, preset_name="agy-pro")
    assert isinstance(provider, AntigravityACPProvider)
    assert getattr(provider, "external_harness") == "antigravity_acp"
    assert resolve_model_locality_from_config(cfg, "agy-pro") == "cloud"


def test_settings_models_oauth_lifecycle_for_antigravity(monkeypatch: pytest.MonkeyPatch):
    spec = find_by_name("antigravity")
    assert spec is not None
    cfg = Config()
    flows = WebUIOAuthFlowRegistry()

    monkeypatch.setattr(
        antigravity_auth,
        "get_antigravity_auth_status",
        lambda _cli=None: antigravity_auth.AntigravityAuthStatus(
            installed=False,
            configured=False,
            detail=antigravity_auth.INSTALL_HINT,
        ),
    )
    status = oauth_provider_status(spec)
    assert status["configured"] is False
    assert status["login_supported"] is False
    assert status["detail"] == antigravity_auth.INSTALL_HINT

    row = _provider_settings_row("antigravity", spec, cfg.providers.antigravity, oauth_provider_status)
    assert row["oauth_detail"] == antigravity_auth.INSTALL_HINT
    assert row["auth_type"] == "oauth"

    fake_flow = SimpleNamespace(
        authorize_url="https://accounts.google.com/o/oauth2/auth",
        no_browser=False,
        remaining_seconds=120,
        expired=False,
        cancel=lambda: None,
    )
    monkeypatch.setattr(antigravity_auth, "start_antigravity_login", lambda **_kw: fake_flow)
    started = login_oauth_provider(
        cfg,
        {"provider": ["antigravity"]},
        oauth_flows=flows,
        config_path=None,
        settings_payload=lambda config_path=None: {"ok": True},
    )
    assert started["status"] == "authorization_required"
    assert started["completion_input"] == "poll"

    monkeypatch.setattr(
        antigravity_auth,
        "complete_antigravity_login",
        lambda _flow, _resp=None: SimpleNamespace(access="antigravity-oauth", account="owner@example.com"),
    )
    completed = complete_oauth_provider(
        {"provider": ["antigravity"], "flow_id": [started["flow_id"]]},
        oauth_flows=flows,
        config_path=None,
        settings_payload=lambda config_path=None: {"completed": True},
    )
    assert completed == {"completed": True}

    logged_out: list[bool] = []
    monkeypatch.setattr(antigravity_auth, "logout_antigravity", lambda _cli=None: logged_out.append(True))
    res = logout_oauth_provider(
        {"provider": ["antigravity"]},
        oauth_flows=flows,
        config_path=None,
        settings_payload=lambda config_path=None: {"logged_out": True},
    )
    assert res == {"logged_out": True}
    assert logged_out == [True]


def test_parse_agy_usage_output_and_quota_cache(monkeypatch: pytest.MonkeyPatch):
    import json

    from kohaku.config.schema import Config
    from kohaku.providers import antigravity_auth
    from kohaku.webui.settings_system import settings_usage_payload

    raw = json.dumps(
        {
            "status": "SUCCESS",
            "command": {
                "name": "usage",
                "data": {
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "buckets": [
                                {
                                    "id": "gemini-weekly",
                                    "name": "Weekly Limit Remaining",
                                    "window": "weekly",
                                    "remaining_fraction": 0.8073,
                                    "reset_time": "2026-12-27T03:32:40Z",
                                },
                                {
                                    "id": "gemini-5h",
                                    "name": "Five Hour Limit Remaining",
                                    "window": "5h",
                                    "remaining_fraction": 0.2385,
                                    "reset_time": "2026-12-20T18:37:07Z",
                                },
                            ],
                        },
                        {
                            "name": "Claude and GPT models",
                            "buckets": [
                                {
                                    "id": "3p-weekly",
                                    "name": "Weekly Limit Remaining",
                                    "window": "weekly",
                                    "remaining_fraction": 0,
                                    "reset_time": "2026-12-26T07:31:09Z",
                                },
                                {
                                    "id": "3p-5h",
                                    "name": "Five Hour Limit Remaining",
                                    "window": "5h",
                                    "disabled": True,
                                    "remaining_fraction": 1,
                                },
                            ],
                        },
                    ]
                },
            },
        }
    )

    parsed = antigravity_auth.parse_agy_usage_output(raw, account="owner@example.com", fetched_at=123.0)
    assert parsed is not None
    assert parsed["provider"] == "antigravity"
    assert parsed["account"] == "owner@example.com"
    assert parsed["fetched_at"] == 123.0
    gemini_buckets = parsed["groups"][0]["buckets"]
    assert [b["window"] for b in gemini_buckets] == ["5h", "weekly"]
    assert gemini_buckets[0]["remaining_percent"] == 24
    assert gemini_buckets[1]["remaining_percent"] == 81
    claude_buckets = parsed["groups"][1]["buckets"]
    assert [b["window"] for b in claude_buckets] == ["5h", "weekly"]
    assert claude_buckets[0]["disabled"] is True
    assert claude_buckets[1]["remaining_percent"] == 0
    assert antigravity_auth.parse_agy_usage_output("not-json") is None
    assert antigravity_auth.parse_agy_usage_output("{}") is None

    antigravity_auth.invalidate_antigravity_quota_cache()
    calls = 0

    def fake_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        assert cmd == ["/fake/agy", "usage", "--json"]
        return SimpleNamespace(returncode=0, stdout=raw, stderr="")

    monkeypatch.setattr(antigravity_auth.subprocess, "run", fake_run)
    monkeypatch.setattr(
        antigravity_auth,
        "get_antigravity_auth_status",
        lambda _cli=None: antigravity_auth.AntigravityAuthStatus(
            installed=True, configured=True, account="owner@example.com", cli_path="/fake/agy"
        ),
    )

    first = antigravity_auth.fetch_antigravity_quota()
    second = antigravity_auth.fetch_antigravity_quota()
    assert first is not None and second is not None
    assert calls == 1

    forced = antigravity_auth.fetch_antigravity_quota(force_refresh=True)
    assert forced is not None
    assert calls == 2

    # Logout invalidates cached quota and skips subprocess when signed out
    antigravity_auth.invalidate_antigravity_quota_cache()
    monkeypatch.setattr(
        antigravity_auth,
        "get_antigravity_auth_status",
        lambda _cli=None: antigravity_auth.AntigravityAuthStatus(
            installed=True, configured=False, account=None, cli_path="/fake/agy"
        ),
    )
    assert antigravity_auth.fetch_antigravity_quota() is None
    assert calls == 2

    # settings_usage_payload only fetches quotas when include_quotas=True
    cfg = Config()
    without_quotas = settings_usage_payload(cfg)
    assert "provider_quotas" not in without_quotas

    monkeypatch.setattr(antigravity_auth, "fetch_antigravity_quota", lambda force_refresh=False: parsed)
    with_quotas = settings_usage_payload(cfg, include_quotas=True)
    assert with_quotas["provider_quotas"] == [parsed]
