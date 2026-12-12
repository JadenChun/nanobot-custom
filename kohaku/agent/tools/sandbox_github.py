"""GitHub credentials for an explicitly configured managed Sandbox."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import stat
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated, cast

import httpx
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from loguru import logger
from pydantic import Field, field_validator

from kohaku.config_base import Base
from kohaku.security.network import PinnedDNSAsyncTransport

_PositiveID = Annotated[int, Field(strict=True, gt=0)]
_KEY_NAME = "sandbox-github-app.pem"
_HELPER_KEY = "credential.https://github.com.helper"
_GITHUB_TOKENS = ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN")


class SandboxGitHubAppConfig(Base):
    """The GitHub.com installation and repositories authorized for Sandbox."""

    app_id: _PositiveID
    installation_id: _PositiveID
    repository_ids: list[_PositiveID] = Field(min_length=1, max_length=500)


class SandboxGitHubCliConfig(Base):
    """The trusted host gh executable and the account authorized for Sandbox."""

    executable: str
    account: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9-]{0,38}$")

    @field_validator("executable")
    @classmethod
    def _absolute_executable(cls, value: str) -> str:
        if not Path(value).is_absolute():
            raise ValueError("The host gh executable path must be absolute")
        return value


def _read_host_github_cli_token(config: SandboxGitHubCliConfig) -> str | None:
    lookup_env = os.environ.copy()
    for name in (*_GITHUB_TOKENS, "GH_DEBUG"):
        lookup_env.pop(name, None)
    lookup_env["GH_PROMPT_DISABLED"] = "1"
    try:
        result = subprocess.run(
            [config.executable, "auth", "token", "--hostname", "github.com", "--user", config.account],
            cwd=Path.home(), env=lookup_env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, timeout=3, check=False,
        )
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    token = result.stdout.strip() if result.returncode == 0 else ""
    return token if token and not any(character.isspace() for character in token) else None


async def host_github_cli_token(config: SandboxGitHubCliConfig) -> str | None:
    token = await asyncio.to_thread(_read_host_github_cli_token, config)
    if token is None:
        logger.warning("Sandbox cannot use the configured GitHub CLI login.")
    return token


def _encode_json(payload: dict[str, object]) -> bytes:
    return base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=")


def _app_jwt(instance_root: Path, app_id: int) -> str:
    key_path = instance_root / "credentials" / _KEY_NAME
    if key_path.resolve(strict=True) != key_path:
        raise ValueError("App key must be in the instance credentials folder")
    file = key_path.stat()
    if not stat.S_ISREG(file.st_mode) or file.st_mode & 0o077 or file.st_nlink != 1:
        raise ValueError("App key must be an owner-only file")
    key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
    if not isinstance(key, rsa.RSAPrivateKey):
        raise ValueError("App key must be RSA")
    now = int(time.time())
    header = _encode_json({"alg": "RS256", "typ": "JWT"})
    claims = _encode_json({"iss": str(app_id), "iat": now - 60, "exp": now + 540})
    message = header + b"." + claims
    signature = key.sign(message, padding.PKCS1v15(), hashes.SHA256())
    return (message + b"." + base64.urlsafe_b64encode(signature).rstrip(b"=")).decode("ascii")


class SandboxGitHubApp:
    """Supply a short-lived installation token without handing over the App key."""

    def __init__(self, config: SandboxGitHubAppConfig) -> None:
        self._config = config
        self._lock = asyncio.Lock()
        self._instance_root: Path | None = None
        self._token: str | None = None
        self._expires_at = 0.0
        self._retry_at = 0.0

    async def _exchange(self, instance_root: Path) -> tuple[str, float]:
        jwt = await asyncio.to_thread(_app_jwt, instance_root, self._config.app_id)
        url = f"https://api.github.com/app/installations/{self._config.installation_id}/access_tokens"
        async with httpx.AsyncClient(
            transport=PinnedDNSAsyncTransport(), follow_redirects=False, timeout=5.0,
        ) as client:
            response = await client.post(
                url,
                headers={"Authorization": f"Bearer {jwt}", "Accept": "application/vnd.github+json"},
                json={"repository_ids": self._config.repository_ids},
            )
            response.raise_for_status()
            body: object = response.json()
        if not isinstance(body, dict):
            raise ValueError("Invalid App token response")
        values = cast(dict[str, object], body)
        token, expiration = values.get("token"), values.get("expires_at")
        if not isinstance(token, str) or not token or not isinstance(expiration, str):
            raise ValueError("Invalid App token response")
        timestamp = datetime.fromisoformat(expiration).timestamp()
        if timestamp <= time.time():
            raise ValueError("GitHub returned an expired App token")
        return token, timestamp

    async def installation_token(self, instance_root: Path) -> str | None:
        async with self._lock:
            if self._instance_root != instance_root:
                self._instance_root = instance_root
                self._token = None
                self._expires_at = self._retry_at = 0.0
            now = time.time()
            if self._expires_at > now + 300:
                return self._token
            if now >= self._retry_at:
                try:
                    self._token, self._expires_at = await self._exchange(instance_root)
                except (OSError, ValueError, TypeError, UnsupportedAlgorithm, httpx.HTTPError):
                    self._retry_at = time.time() + 30
                    logger.warning("Sandbox GitHub App authentication is unavailable.")
            return self._token if self._expires_at > time.time() else None


def configure_sandbox_github_environment(env: dict[str, str], token: str | None) -> None:
    """Configure gh and the HTTPS Git helper for the selected credential."""
    for name in _GITHUB_TOKENS:
        env.pop(name, None)
    env["GH_HOST"] = "github.com"
    env["GH_PROMPT_DISABLED"] = "1"
    try:
        count = max(0, int(env.get("GIT_CONFIG_COUNT", "0")))
    except ValueError:
        count = 0
    env[f"GIT_CONFIG_KEY_{count}"] = _HELPER_KEY
    env[f"GIT_CONFIG_VALUE_{count}"] = ""
    env[f"GIT_CONFIG_KEY_{count + 1}"] = _HELPER_KEY
    env[f"GIT_CONFIG_VALUE_{count + 1}"] = "!gh auth git-credential"
    env["GIT_CONFIG_COUNT"] = str(count + 2)
    if token:
        env["GH_TOKEN"] = token
