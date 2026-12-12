"""Exercise ordinary commands and GitHub App auth through managed exec."""

import base64
import json
import shlex
import shutil
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from pydantic import ValidationError

from kohaku.agent.tools.sandbox import managed_bwrap_available
from kohaku.agent.tools.shell import ExecTool, ExecToolConfig
from kohaku.context_repo import ResourceAccessPolicy
from kohaku.security.folder_grants import FolderGrantStore

_APP = {"appId": 10, "installationId": 20, "repositoryIds": [30, 31]}


def _policy(
    root: Path, *, managed: bool = True, read_only: Path | None = None,
) -> ResourceAccessPolicy:
    workspace = root / "workspace"
    workspace.mkdir()
    store = FolderGrantStore(agent_home=workspace, instance_root=root / "instance")
    if read_only is not None:
        store.upsert(
            {"path": str(read_only), "file_access": "read_only", "commands": False},
            expected_revision=0,
        )
    return ResourceAccessPolicy(workspace=workspace, folder_grants=store.view, sandbox_default=managed)


@pytest.mark.parametrize("login", [False, True])
async def test_managed_shell_finds_configured_and_user_tools(tmp_path, monkeypatch, login):
    if not managed_bwrap_available():
        pytest.skip("requires Linux bubblewrap")
    outside = tmp_path / "readonly"
    outside.mkdir()
    policy = _policy(tmp_path, read_only=outside)
    home = policy.workspace / "home"
    prefix = policy.workspace / "prefix"
    suffix = policy.workspace / "suffix"
    user_bin = home / ".local" / "bin"
    for directory, name in ((prefix, "prefix-tool"), (suffix, "suffix-tool"), (user_bin, "user-tool")):
        directory.mkdir(parents=True)
        executable = directory / name
        executable.write_text(f"#!/bin/sh\nprintf '%s\\n' {name}\n")
        executable.chmod(0o700)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    tool = ExecTool.from_exec_config(
        ExecToolConfig(path_prepend=str(prefix), path_append=str(suffix)),
        working_dir=str(policy.workspace),
        resource_policy=policy,
    )
    output = await tool.execute(
        f"set -e; uname >/dev/null; prefix-tool; suffix-tool; user-tool; "
        f"touch inside; if touch {shlex.quote(str(outside / 'blocked'))}; then exit 1; fi",
        login=login,
    )
    assert "Exit code: 0" in str(output)
    assert all(name in str(output) for name in ("prefix-tool", "suffix-tool", "user-tool"))
    assert (policy.workspace / "inside").is_file()
    assert not (outside / "blocked").exists()
    protected = policy.workspace / "keep"
    protected.mkdir()
    assert "blocked by deny pattern filter" in str(await tool.execute("rm -rf keep"))
    assert protected.is_dir()


def test_github_app_config_is_opt_in_and_requires_repository_scope():
    assert ExecToolConfig().sandbox_github_app is None
    ExecToolConfig.model_validate({"sandboxGithubApp": _APP})
    for invalid in ({"appId": 10}, {**_APP, "appId": "10"}, {**_APP, "installationId": 0}, {**_APP, "repositoryIds": []}):
        with pytest.raises(ValidationError):
            ExecToolConfig.model_validate({"sandboxGithubApp": invalid})


def test_host_github_cli_config_requires_one_explicit_login():
    assert ExecToolConfig().sandbox_github_cli is None
    login = {"executable": "/opt/bin/gh", "account": "fixture-user"}
    ExecToolConfig.model_validate({"sandboxGithubCli": login})
    for invalid in (
        {"sandboxGithubCli": {**login, "executable": "gh"}},
        {"sandboxGithubCli": login, "sandboxGithubApp": _APP},
    ):
        with pytest.raises(ValidationError):
            ExecToolConfig.model_validate(invalid)


async def test_host_github_cli_login_serves_managed_git_and_gh(tmp_path, monkeypatch):
    gh = shutil.which("gh")
    if not managed_bwrap_available() or not gh or not shutil.which("git"):
        pytest.skip("requires Linux bubblewrap, gh, and Git")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GH_TOKEN", "fixture-ambient-token")
    lookup = tmp_path / "host-gh"
    events = tmp_path / "host-lookups"
    fail = tmp_path / "fail-lookup"
    lookup.write_text(
        "#!/bin/sh\n"
        f"echo lookup >> {shlex.quote(str(events))}\n"
        f"test ! -e {shlex.quote(str(fail))} || exit 1\n"
        'if test -n "${GH_TOKEN-}"; then printf "%s\\n" "$GH_TOKEN"; exit; fi\n'
        'if test "$*" = "auth token --hostname github.com --user fixture-user"; then\n'
        '    printf "%s\\n" fixture-stored-token\n'
        'else\n'
        '    printf "%s\\n" fixture-default-account-token\n'
        'fi\n'
    )
    lookup.chmod(0o700)
    policy = _policy(tmp_path)
    cfg = ExecToolConfig.model_validate({
        "sandboxGithubCli": {"executable": str(lookup), "account": "fixture-user"},
        "pathPrepend": str(Path(gh).parent),
    })
    inside = ExecTool.from_exec_config(cfg, working_dir=str(policy.workspace), resource_policy=policy)
    offline = ExecTool.from_exec_config(
        cfg.model_copy(update={"sandbox_allow_local_binding": False}),
        working_dir=str(policy.workspace), resource_policy=policy,
    )
    separate = tmp_path / "native"
    separate.mkdir()
    native = _policy(separate, managed=False)
    ordinary = ExecTool.from_exec_config(cfg, working_dir=str(native.workspace), resource_policy=native)
    disabled = ExecTool(working_dir=str(policy.workspace), resource_policy=policy)
    check_no_token = 'test -z "${GH_TOKEN-}" && printf "ordinary command completed\\n"'
    for tool in (ordinary, offline, disabled):
        result = str(await tool.execute(check_no_token))
        assert "ordinary command completed" in result
        assert "Exit code: 0" in result
        assert not events.exists()

    result = str(await inside.execute(
        'set -e; test "$(gh auth token)" = fixture-stored-token; '
        'printf "protocol=https\\nhost=github.com\\n\\n" | git credential fill '
        '| grep -Fxq password=fixture-stored-token; printf "credentials verified\\n"'
    ))
    assert "credentials verified" in result
    assert "Exit code: 0" in result
    assert "fixture-stored-token" not in result
    assert events.read_text().splitlines() == ["lookup"]

    fail.touch()
    result = str(await inside.execute(check_no_token))
    assert "ordinary command completed" in result
    assert "Exit code: 0" in result
    assert events.read_text().splitlines() == ["lookup", "lookup"]


async def test_github_app_credentials_stay_in_the_managed_scope(tmp_path, monkeypatch):
    gh = shutil.which("gh")
    if not managed_bwrap_available() or not gh or not shutil.which("git"):
        pytest.skip("requires Linux bubblewrap, gh, and Git")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GH_TOKEN", "fixture-personal-token")
    policy = _policy(tmp_path)
    key_path = tmp_path / "instance" / "credentials" / "sandbox-github-app.pem"
    key_path.parent.mkdir()
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    ))
    key_path.chmod(0o600)
    requests = 0
    now = 1_800_000_000.0
    unavailable = False

    def token_endpoint(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        assert str(request.url) == "https://api.github.com/app/installations/20/access_tokens"
        assert request.method == "POST"
        scheme, jwt = request.headers["Authorization"].split(" ", 1)
        header, claims, signature = jwt.encode().split(b".")
        assert scheme == "Bearer"
        key.public_key().verify(
            base64.urlsafe_b64decode(signature + b"=="), header + b"." + claims,
            padding.PKCS1v15(), hashes.SHA256(),
        )
        assert json.loads(base64.urlsafe_b64decode(claims + b"=="))["iss"] == "10"
        assert json.loads(request.content) == {"repository_ids": [30, 31]}
        if unavailable:
            return httpx.Response(503)
        expiration = datetime.fromtimestamp(now + 3600, timezone.utc).isoformat()
        return httpx.Response(201, json={"token": f"fixture-installation-{requests}", "expires_at": expiration})

    monkeypatch.setattr(
        "kohaku.agent.tools.sandbox_github.PinnedDNSAsyncTransport",
        lambda: httpx.MockTransport(token_endpoint),
    )
    monkeypatch.setattr("kohaku.agent.tools.sandbox_github.time", SimpleNamespace(time=lambda: now))

    cfg = ExecToolConfig.model_validate({
        "sandboxGithubApp": _APP,
        "pathPrepend": str(Path(gh).parent),
        "allowedEnvKeys": ["GH_TOKEN"],
    })
    default = ExecTool(working_dir=str(policy.workspace), resource_policy=policy)
    assert "Exit code: 0" in str(await default.execute('test -z "${GH_TOKEN-}"'))
    assert requests == 0
    managed = ExecTool.from_exec_config(cfg, working_dir=str(policy.workspace), resource_policy=policy)

    async def assert_token(expected: str) -> None:
        quoted = shlex.quote(expected)
        command = (
            f'set -e; test "$(gh auth token)" = {quoted}; '
            f'printf "protocol=https\\nhost=github.com\\n\\n" | git credential fill '
            f'| grep -Fxq password={quoted}; '
            'if printf "protocol=https\\nhost=example.invalid\\n\\n" | git credential fill '
            '>/dev/null 2>&1; then exit 1; fi; '
            f'test ! -s {shlex.quote(str(key_path))}; printf "credentials verified\\n"'
        )
        output = str(await managed.execute(command))
        assert "credentials verified" in output
        assert "Exit code: 0" in output
        assert expected not in output

    await assert_token("fixture-installation-1")
    await assert_token("fixture-installation-1")
    assert requests == 1
    now += 3601
    await assert_token("fixture-installation-2")
    assert requests == 2

    # Explicitly configured App credentials apply only to a network-enabled Sandbox.
    outside = tmp_path / "outside"
    outside.mkdir()
    native = _policy(outside, managed=False)
    without_personal_token = cfg.model_copy(update={"allowed_env_keys": []})
    ordinary = ExecTool.from_exec_config(
        without_personal_token, working_dir=str(native.workspace), resource_policy=native,
    )
    assert "Exit code: 0" in str(await ordinary.execute('test -z "${GH_TOKEN-}"'))
    offline = ExecTool.from_exec_config(
        cfg.model_copy(update={"sandbox_allow_local_binding": False}),
        working_dir=str(policy.workspace), resource_policy=policy,
    )
    assert "Exit code: 0" in str(await offline.execute('test -z "${GH_TOKEN-}"'))
    assert requests == 2

    unavailable = True
    now += 3601
    result = await managed.execute('test -z "${GH_TOKEN-}" && printf "ordinary command completed\\n"')
    assert "ordinary command completed" in str(result)
    assert "Exit code: 0" in str(result)
    assert requests == 3
