"""LLMProvider adapter and model catalog for Google Antigravity (via ``agy``)."""

from __future__ import annotations

import asyncio
import json
from typing import Any, cast

from kohaku.providers.antigravity_auth import (
    INSTALL_HINT,
    fetch_antigravity_models,
    find_agy_binary,
    split_antigravity_model,
)
from kohaku.providers.base import LLMProvider, LLMResponse, LLMUsage
from kohaku.providers.oauth_credentials import CredentialOwner
from kohaku.providers.oauth_model_catalog import (
    OAuthModelCatalog,
    OAuthModelCatalogSnapshot,
)
from kohaku.providers.registry import ProviderModelSpec

_GEMINI_EFFORTS = ("low", "medium", "high", "xhigh")
_CLAUDE_EFFORTS = ("low", "medium", "high")

_ANTIGRAVITY_FALLBACK_MODELS: tuple[ProviderModelSpec, ...] = (
    ProviderModelSpec(
        id="antigravity/gemini-4-neon",
        label="Gemini Neon",
        owned_by="Google Antigravity",
        context_window=1_048_576,
        reasoning_efforts=_GEMINI_EFFORTS,
        aliases=("gemini-4-neon",),
    ),
    ProviderModelSpec(
        id="antigravity/gemini-4-carbon",
        label="Gemini Carbon",
        owned_by="Google Antigravity",
        context_window=1_048_576,
        reasoning_efforts=("low", "medium", "high"),
        aliases=("gemini-4-carbon",),
    ),
    ProviderModelSpec(
        id="antigravity/gemini-helium",
        label="Gemini Helium",
        owned_by="Google Antigravity",
        context_window=1_048_576,
        reasoning_efforts=_GEMINI_EFFORTS,
        aliases=("gemini-helium",),
    ),
    ProviderModelSpec(
        id="antigravity/gemini-4-hydrogen",
        label="Gemini Hydrogen",
        owned_by="Google Antigravity",
        context_window=1_048_576,
        reasoning_efforts=_GEMINI_EFFORTS,
        aliases=("gemini-4-hydrogen",),
    ),
    ProviderModelSpec(
        id="antigravity/claude-sonnet-5-5",
        label="Claude Sonnet 5.5",
        owned_by="Google Antigravity",
        context_window=200_000,
        reasoning_efforts=_CLAUDE_EFFORTS,
        aliases=("claude-sonnet-5-5",),
    ),
    ProviderModelSpec(
        id="antigravity/claude-opus-5-5",
        label="Claude Opus 5.5",
        owned_by="Google Antigravity",
        context_window=200_000,
        reasoning_efforts=_CLAUDE_EFFORTS,
        aliases=("claude-opus-5-5",),
    ),
)

_ANTIGRAVITY_MODEL_CATALOG = OAuthModelCatalog(
    fallback_models=_ANTIGRAVITY_FALLBACK_MODELS,
    fetch=lambda _proxy: fetch_antigravity_models(),
)


def get_antigravity_model_catalog(
    proxy: str | None = None,
    *,
    owner: CredentialOwner | None = None,
) -> OAuthModelCatalogSnapshot:
    """Return cached or freshly queried models from the local ``agy`` CLI."""
    return _ANTIGRAVITY_MODEL_CATALOG.get(cache_key="antigravity", owner=owner, proxy=proxy)


def invalidate_antigravity_model_catalog(owner: CredentialOwner | None = None) -> None:
    """Clear cached Antigravity model discovery entries after sign-in/out."""
    _ANTIGRAVITY_MODEL_CATALOG.invalidate(owner=owner)


def _format_messages_prompt(messages: list[dict[str, Any]]) -> str:
    sections: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).upper()
        content: object = msg.get("content", "")
        if isinstance(content, str):
            text = content
        elif isinstance(content, list):
            parts: list[str] = []
            for block in cast(list[object], content):
                if isinstance(block, dict):
                    block_map = cast(dict[object, object], block)
                    block_text = block_map.get("text")
                    if isinstance(block_text, str):
                        parts.append(block_text)
                elif isinstance(block, str):
                    parts.append(block)
            text = "\n".join(parts)
        else:
            text = str(content)
        if text.strip():
            sections.append(f"[{role}]\n{text}")
    return "\n\n".join(sections)


def _parse_int(value: object) -> int:
    return value if type(value) is int and value >= 0 else 0


class AntigravityACPProvider(LLMProvider):
    """Provider marker for ACP turns plus single-shot ``agy -p`` fallback for internal calls."""

    external_harness: str | None = "antigravity_acp"
    model_transport: str | None = "provider_coupled"

    def __init__(
        self,
        default_model: str = "antigravity/gemini-4-neon",
        *,
        provider_name: str = "antigravity",
        cli_path: str | None = None,
    ) -> None:
        super().__init__(api_key=None, api_base=None, provider_name=provider_name)
        self.default_model = default_model
        self.cli_path = cli_path

    def get_default_model(self) -> str:
        return self.default_model

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        del max_tokens, temperature, tool_choice
        if tools:
            return LLMResponse(
                content="Error: Antigravity tool turns must run through the Antigravity ACP harness.",
                finish_reason="error",
            )
        binary = find_agy_binary(self.cli_path)
        if binary is None:
            return LLMResponse(content=INSTALL_HINT, finish_reason="error")
        base_model, implicit_effort = split_antigravity_model(model or self.default_model)
        effort = (reasoning_effort or implicit_effort or "").strip().lower()
        if effort == "none":
            # Internal reviewers request the lowest effort. agy rejects unsupported levels.
            spec = _ANTIGRAVITY_MODEL_CATALOG.peek(base_model) or next(
                (item for item in _ANTIGRAVITY_FALLBACK_MODELS if base_model in item.aliases),
                None,
            )
            effort = spec.reasoning_efforts[0] if spec and spec.reasoning_efforts else ""
        prompt = _format_messages_prompt(messages)
        if not prompt:
            return LLMResponse(content="", finish_reason="stop")
        cmd = [
            binary,
            "-p",
            prompt,
            "--output-format",
            "json",
            "--model",
            base_model,
            "--mode",
            "plan",
            "--disable-slash-commands",
            "--sandbox",
        ]
        if effort in {"none", "low", "medium", "high", "xhigh", "max"}:
            cmd.extend(["--effort", effort])
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=8 * 1024 * 1024,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=120)
        except asyncio.TimeoutError:
            return LLMResponse(
                content="Antigravity request timed out.",
                finish_reason="error",
                error_kind="timeout",
                error_should_retry=True,
            )
        except OSError as exc:
            return self._error_response_from_exception(exc)

        raw_out = stdout.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0:
            err_text = stderr.decode("utf-8", errors="replace").strip() or raw_out
            return LLMResponse(
                content=err_text[:500] or f"agy exited with status {proc.returncode}",
                finish_reason="error",
            )
        try:
            parsed: object = json.loads(raw_out)
        except json.JSONDecodeError:
            return LLMResponse(content=raw_out, finish_reason="stop")
        if not isinstance(parsed, dict):
            return LLMResponse(content=raw_out, finish_reason="stop")
        payload = cast(dict[str, object], parsed)
        response_text = payload.get("response")
        content = response_text if isinstance(response_text, str) else raw_out
        usage: LLMUsage | None = None
        raw_usage = payload.get("usage")
        if isinstance(raw_usage, dict):
            usage_map = cast(dict[str, object], raw_usage)
            raw_input = _parse_int(usage_map.get("input_tokens"))
            output_tokens = _parse_int(usage_map.get("output_tokens"))
            cache_read = _parse_int(usage_map.get("cache_read_tokens"))
            cache_write = _parse_int(usage_map.get("cache_write_tokens"))
            raw_total = _parse_int(usage_map.get("total_tokens"))
            cache_total = cache_read + cache_write
            if (
                raw_total > 0
                and raw_input >= cache_total
                and raw_input + output_tokens == raw_total
            ):
                logical_input = raw_input
            else:
                logical_input = raw_input + cache_total
            usage = LLMUsage.reported(
                input_tokens=logical_input,
                output_tokens=output_tokens,
                total_tokens=raw_total or None,
                cache_read_tokens=cache_read or None,
                cache_write_tokens=cache_write or None,
            )
        return LLMResponse(
            content=content,
            finish_reason="stop",
            usage=usage,
            response_provider=self.provider_name,
            response_model=base_model,
        )
