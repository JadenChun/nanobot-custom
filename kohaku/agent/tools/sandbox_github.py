"""GitHub App credentials for an explicitly configured managed Sandbox."""

from __future__ import annotations

import asyncio
import base64
import json
import stat
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated, cast

import httpx
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from loguru import logger
from pydantic import Field

from kohaku.config_base import Base
from kohaku.security.network import PinnedDNSAsyncTransport

_PositiveID = Annotated[int, Field(strict=True, gt=0)]
_KEY_NAME = "sandbox-github-app.pem"
_HELPER_KEY = "credential.https://github.com.helper"


class SandboxGitHubAppConfig(Base):
    """The GitHub.com installation and repositories authorized for Sandbox."""

    app_id: _PositiveID
    installation_id: _PositiveID
    repository_ids: list[_PositiveID] = Field(min_length=1, max_length=500)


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

    async def _installation_token(self, instance_root: Path) -> str | None:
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

    async def configure_environment(
        self, instance_root: Path, env: dict[str, str], *, network_enabled: bool,
    ) -> None:
        """Use standard gh and Git settings without falling back to a host login."""
        for name in ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"):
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
        if network_enabled and (token := await self._installation_token(instance_root)):
            env["GH_TOKEN"] = token
