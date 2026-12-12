"""Full access shell behavior with an owned permission grant."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from kohaku.agent.auto_review import check_auto_review_eligibility
from kohaku.agent.policy import RiskyActionPolicy
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.tools.shell import ExecTool
from kohaku.config.schema import ToolPermissionsConfig
from kohaku.context_repo import ResourceAccessPolicy
from kohaku.providers.base import ToolCallRequest
from kohaku.security.desktop_permissions import DesktopPermissionOwner
from kohaku.security.folder_grants import FolderGrantStore
from kohaku.security.network import bind_network_policy_for_cidrs, validate_url_target
from kohaku.security.workspace_access import (
    bind_workspace_scope,
    build_workspace_scope,
    reset_workspace_scope,
)
from tests.darwin.gate import requires_native_supervisor


@pytest.fixture
def shell_config(tmp_path: Path):
    instance = tmp_path / "instance"
    store = FolderGrantStore(
        agent_home=tmp_path, instance_root=instance, path=instance / "folder-grants.json",
    )
    return {
        "working_dir": str(tmp_path),
        "resource_policy": ResourceAccessPolicy(workspace=tmp_path, folder_grants=store.view),
    }


@pytest.fixture
def full_access(tmp_path: Path):
    owner = DesktopPermissionOwner()
    reference = owner.enable_full(
        session_key="websocket:full-exec-test",
        source_binding={"store_identity": "test", "incarnation": "test", "generation": 0},
        persistent=True,
        existing=True,
        local=True,
        idle=True,
        configured_sandbox=False,
        supervisor_available=True,
        stores_healthy=True,
    )
    token = bind_workspace_scope(
        build_workspace_scope(tmp_path, "full", source_channel="websocket"),
        permission_owner=owner,
        full_reference=reference,
    )
    try:
        yield
    finally:
        reset_workspace_scope(token)


@pytest.mark.parametrize("scope", ["default", "full_access"])
@pytest.mark.parametrize("command", [
    "llwmctl operations list | grep -iE 'shutdown|restart|update'",
    """jq -c '{restart:[.operations[]?|select(tostring|test("shutdown|app.restart"))]}'""",
    'git commit -m "fix reboot and shutdown handling"',
    'echo "poweroff" / rg -n "mkfs" docs/',
    r"echo $'it\'s a test'",
    r"python3 -c $'import sys\nprint(\'hi\')'",
    "echo $((a << 1))",
    "(( x = 1 << 2 )) && echo $x",
])
def test_shell_accepts_quoted_command_names(request, scope, tmp_path, shell_config, command):
    if scope == "full_access":
        request.getfixturevalue(scope)
    tool = ExecTool(**shell_config)
    assert tool.approval_preflight(command=command) == tmp_path


@pytest.mark.parametrize("scope", ["default", "full_access"])
@pytest.mark.parametrize("command", [
    "shutdown -h now", "sudo shutdown -r now", "/sbin/reboot",
    "echo ok && poweroff", "systemctl poweroff", 'bash -c "shutdown -h now"',
    "sh -lc 'reboot'", "echo $(poweroff)", "echo `poweroff`",
    "rm -rf /", "rm -rf /*", "rm -rf ~", "rm -rf $HOME", "sudo rm -rf /",
    "mkfs.ext4 /dev/sda1", "dd if=/dev/zero of=/dev/sda", "echo x > /dev/sda",
    ":(){ :|:& };:", "echo x > history.jsonl", "sed -i 's/a/b/' .dream_cursor",
    "bash -c -- 'shutdown -h now'", "sh -e -c -- 'rm -rf /'",
    "bash -o errexit -c 'shutdown -h now'",
    "env -S 'shutdown -h now'", "setsid shutdown -h now", "stdbuf -oL shutdown -h now",
    "ionice -c3 shutdown -h now", "eval 'shutdown -h now'",
    "cp /tmp/evil history.jsonl -f", "mv -f /tmp/evil .dream_cursor -v",
    "cp -t history.jsonl /tmp/evil", "cp --target-directory=history.jsonl /tmp/evil",
    "rm -rf ${HOME}/..", "cd / && rm -rf *", "cd ~ && rm -rf ./*",
])
def test_shell_keeps_hard_denials(request, scope, tmp_path, command):
    if scope == "full_access":
        request.getfixturevalue(scope)
    result = ExecTool(working_dir=str(tmp_path)).approval_preflight(command=command)
    assert "blocked by deny pattern filter" in str(result)


@pytest.mark.parametrize("command", ["rm -rf /tmp/llwm-publish", "rm -f scratch.txt"])
async def test_bounded_deletion_uses_full_access_policy(full_access, tmp_path, shell_config, command):
    tool = ExecTool(**shell_config)
    registry = ToolRegistry()
    registry.register(tool)
    call = ToolCallRequest(id="remove", name="exec", arguments={"command": command})
    for profile, expected in (("autonomous", False), ("strict", True)):
        policy = RiskyActionPolicy(
            workspace=tmp_path, permissions=ToolPermissionsConfig(profile=profile),
        ).for_tools(registry)
        decision = await policy.evaluate(messages=[], tool_calls=[call])
        assert decision.requires_approval is expected
        assert decision.stop_reason == ("approval_required" if expected else None)
    assert tool.approval_preflight(command=command) == tmp_path
    configured = ExecTool(working_dir=str(tmp_path), deny_patterns=[r"\brm\b"], allow_patterns=[r".*"])
    assert "blocked by deny pattern filter" in str(configured.approval_preflight(command=command))


@pytest.mark.parametrize("command,eligible", [
    ("llwmctl operations list | grep -iE 'shutdown|restart'", True),
    ("shutdown -h now", False),
    ("rm -rf /", False),
])
def test_auto_review_checks_the_executable(tmp_path, command, eligible):
    call = ToolCallRequest(id="review", name="exec", arguments={"command": command})
    reason = check_auto_review_eligibility(call, permissions=None, workspace=tmp_path)
    assert (reason is None) is eligible


@pytest.mark.parametrize(
    "url",
    [
        "http://10.0.0.2/",
        "http://172.16.0.2/",
        "http://192.168.1.50/",
        "http://100.64.0.1:8080/",
        "http://[fd00::1]:8080/",
    ],
)
@pytest.mark.parametrize("local_services", [True, False])
async def test_full_access_shell_lan_url_respects_local_services(
    full_access, tmp_path, shell_config, url, local_services,
):
    tool = ExecTool(**shell_config, webui_allow_local_service_access=local_services)
    registry = ToolRegistry()
    registry.register(tool)
    policy = RiskyActionPolicy(
        workspace=tmp_path, permissions=ToolPermissionsConfig(profile="autonomous"),
    ).for_tools(registry)
    call = ToolCallRequest(id="lan", name="exec", arguments={"command": f"curl {url}"})
    decision = await policy.evaluate(messages=[], tool_calls=[call])
    assert decision.stop_reason == (None if local_services else "approval_required")
    assert tool.approval_preflight(**call.arguments) == tmp_path
    assert tool.private_network_approval_requested(call.arguments["command"]) is not local_services
    assert not validate_url_target(url)[0]


@pytest.mark.parametrize(
    "command",
    [
        "docker exec svc python3 -c 'urllib.request.urlopen(\"http://host.docker.internal:17850/healthz\")'",
        "curl http://service:8080/v1/responses",
        "curl http://$HOST:8080/health",
    ],
)
@pytest.mark.parametrize("local_services", [True, False])
async def test_full_access_shell_unresolved_url_respects_local_services(
    full_access, tmp_path, shell_config, monkeypatch, command, local_services,
):
    import socket

    def _unresolvable(*_args, **_kwargs):
        raise socket.gaierror(-2, "Name or service not known")

    monkeypatch.setattr("kohaku.security.network.socket.getaddrinfo", _unresolvable)
    tool = ExecTool(**shell_config, webui_allow_local_service_access=local_services)
    registry = ToolRegistry()
    registry.register(tool)
    policy = RiskyActionPolicy(
        workspace=tmp_path, permissions=ToolPermissionsConfig(profile="autonomous"),
    ).for_tools(registry)
    call = ToolCallRequest(id="unresolved", name="exec", arguments={"command": command})
    decision = await policy.evaluate(messages=[], tool_calls=[call])
    assert decision.stop_reason == (None if local_services else "approval_required")
    assert tool.approval_preflight(**call.arguments) == tmp_path
    assert tool.private_network_approval_requested(command) is not local_services


@pytest.mark.parametrize("url", ["http://169.254.169.254/", "http://[fe80::1]/"])
def test_full_access_shell_keeps_link_local_blocked(full_access, tmp_path, url):
    tool = ExecTool(working_dir=str(tmp_path))
    with bind_network_policy_for_cidrs(["169.254.0.0/16", "fe80::/10"]):
        command = f"curl {url}"
        assert "internal/private URL" in str(tool.approval_preflight(command=command))
        assert not tool.private_network_approval_requested(command)
        assert not validate_url_target(url)[0]


@requires_native_supervisor
@pytest.mark.parametrize("launch", [
    "codex --full-auto", "claude --dangerously-skip-permissions", "gemini -y",
])
@pytest.mark.parametrize("login", [False, True])
async def test_full_access_launch_uses_host_session(
    full_access, tmp_path, shell_config, monkeypatch, launch, login,
):
    user_bin = tmp_path / ".local" / "bin"
    user_bin.mkdir(parents=True)
    program = user_bin / launch.split()[0]
    program.write_text("#!/bin/sh\nprintf '%s\\n' \"$1\" \"$PATH\"\n", encoding="utf-8")
    program.chmod(0o755)
    tool = ExecTool(
        **shell_config,
        path_prepend="/test/prepend:" if login else "/test/prepend",
        path_append="/test/append:" if login else "/test/append",
    )
    registry = ToolRegistry()
    registry.register(tool)
    policy = RiskyActionPolicy(
        workspace=tmp_path, permissions=ToolPermissionsConfig(profile="autonomous"),
    ).for_tools(registry)
    call = ToolCallRequest(
        id="nested", name="exec", arguments={"command": launch, "shell": "bash", "login": login},
    )
    assert (await policy.evaluate(messages=[], tool_calls=[call])).action == "allow"
    monkeypatch.setenv("HOME", str(tmp_path))
    gateway_path = "/usr/local/bin:/usr/bin:/bin"
    profile_path = "/local/profile/bin:/usr/bin:/bin"
    monkeypatch.setenv("PATH", gateway_path)
    (tmp_path / ".bash_profile").write_text(f"export PATH=:{profile_path}::\n", encoding="utf-8")
    result = await tool.execute(**call.arguments)
    assert launch.split()[1] in str(result)
    assert os.pathsep.join(("/test/prepend", profile_path if login else gateway_path,
                           str(user_bin), "/test/append")) in str(result).splitlines()
    assert "Exit code: 0" in str(result)
