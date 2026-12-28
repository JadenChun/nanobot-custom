"""Home's MCP status tool and the failure reasons behind it."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from kohaku.agent.tools.mcp import MCPProvider, classify_mcp_failure, connect_mcp_servers
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.config.schema import MCPServerConfig
from kohaku.webui.mcp_home import McpServersTool
from kohaku.webui.mcp_presets_api import attach_mcp_runtime_status

_SECRETS = ("sk-secret-arg", "sk-secret-env", "sk-secret-path", "sk-secret-query", "hunter2", "sk-hdr")


def _servers() -> dict[str, MCPServerConfig]:
    return {
        "local": MCPServerConfig(
            command="/opt/sk-secret-path/missing-program",
            args=["--key", "sk-secret-arg"],
            env={"TOKEN": "sk-secret-env"},
        ),
        "remote": MCPServerConfig(
            url="http://bob:hunter2@127.0.0.1:9/sk-secret-path?token=sk-secret-query",
            headers={"Authorization": "sk-hdr"},
        ),
    }


async def test_status_tool_reports_reasons_without_leaking_the_setup(tmp_path: Path) -> None:
    provider = MCPProvider(_servers(), ToolRegistry())
    await provider.connect()
    tool = McpServersTool(provider, tmp_path)

    outputs = [await tool.execute(action="list")]
    for action in ("test", "reconnect"):
        for name in ("local", "remote"):
            outputs.append(await tool.execute(action=action, name=name))

    for output in outputs:
        assert not any(secret in output for secret in _SECRETS)
    rows = {row["name"]: row for row in json.loads(outputs[0])["servers"]}
    assert rows["local"]["program"] == "missing-program"
    assert rows["local"]["reason"] == "Program not found"
    assert rows["remote"]["host"] == "127.0.0.1"
    assert rows["remote"]["reason"] == "Address blocked"


async def test_reconnect_does_not_read_the_config() -> None:
    def loader() -> dict[str, MCPServerConfig]:
        raise AssertionError("config was read")

    provider = MCPProvider(_servers(), ToolRegistry(), server_loader=loader)
    assert await provider.reconnect_server("local") == "program_not_found"
    assert provider.runtime_report() == {"local": "failed:program_not_found"}


async def test_connect_records_wrong_setup() -> None:
    failures: dict = {}
    await connect_mcp_servers({"empty": MCPServerConfig()}, ToolRegistry(), failures=failures)
    assert failures == {"empty": "wrong_setup"}


@pytest.mark.parametrize(("status", "reason"), [(401, "key_missing"), (500, "unknown")])
def test_http_errors_are_classified(status: int, reason: str) -> None:
    request = httpx.Request("GET", "https://example.com")
    error = httpx.HTTPStatusError("x", request=request, response=httpx.Response(status))
    assert classify_mcp_failure(ExceptionGroup("g", [error])) == reason


def test_settings_rows_carry_the_reason() -> None:
    payload = {"presets": [{"name": "a", "installed": True, "configured": True}]}
    row = attach_mcp_runtime_status(payload, {"a": "failed:timed_out"})["presets"][0]
    assert (row["runtime_status"], row["failure_reason"]) == ("failed", "timed_out")


@pytest.mark.parametrize(
    ("status", "expected"),
    [(401, "sign_in_needed"), (403, "permission_denied")],
)
def test_unfamiliar_remote_server(status, expected):
    response = httpx.Response(
        status,
        request=httpx.Request("POST", "https://example.org/mcp"),
        headers={
            "WWW-Authenticate": (
                'Bearer resource_metadata="https://example.org/.well-known/'
                'oauth-protected-resource/mcp"'
            ),
        },
    )
    with pytest.raises(httpx.HTTPStatusError) as error:
        response.raise_for_status()
    assert classify_mcp_failure(error.value) == expected
