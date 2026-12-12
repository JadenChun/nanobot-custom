"""Output-token budget used when no explicit ``max_tokens`` is configured.

Codex never sends an output cap to OpenAI models, and OpenCode strips it for
OpenAI because the cap also bounds hidden reasoning tokens. Both reserve room
for the reply through compaction instead (Codex compacts at 90% of the window).

Kohaku follows the same split. An unset ``max_tokens`` resolves to a local
budget that request admission and compaction keep free. Providers whose API
makes the cap optional leave it off the wire; providers that need a value
receive a bounded one. An explicitly configured ``max_tokens`` is always sent.
"""

from __future__ import annotations

import re

# Codex compacts at 90% of the context window, leaving a tenth for the reply.
AUTO_OUTPUT_WINDOW_DIVISOR = 10
AUTO_OUTPUT_TOKENS_MIN = 1_024
# OpenCode's fallback output limit and its Claude thinking ceiling.
AUTO_OUTPUT_TOKENS_MAX = 32_000
# Budget when the context window is unknown; matches the historical default.
UNKNOWN_WINDOW_OUTPUT_TOKENS = 4_096
# Chat Completions models other than OpenAI reasoning models, and non-Claude
# models on Anthropic-compatible APIs, still receive a cap: Kohaku has no
# per-model output limits, and strict providers reject a cap above the model
# maximum. This matches the previous preset default.
CHAT_COMPLETIONS_AUTO_OUTPUT_CAP = 8_192
# Claude 3 models before 3.7 accept at most 4,096 (Haiku/Opus) or 8,192 tokens.
LEGACY_CLAUDE_AUTO_OUTPUT_CAP = 4_096
_LEGACY_CLAUDE_RE = re.compile(r"claude-3-(?!7)")


def auto_output_token_budget(context_window_tokens: int | None) -> int:
    """Return the output budget reserved when ``max_tokens`` is not configured."""
    if context_window_tokens is None or context_window_tokens <= 0:
        return UNKNOWN_WINDOW_OUTPUT_TOKENS
    share = context_window_tokens // AUTO_OUTPUT_WINDOW_DIVISOR
    return max(AUTO_OUTPUT_TOKENS_MIN, min(AUTO_OUTPUT_TOKENS_MAX, share))


def resolve_output_token_budget(
    max_tokens: int | None,
    context_window_tokens: int | None,
) -> int:
    """Return the configured cap, or the automatic budget when unset."""
    if max_tokens is not None:
        return max_tokens
    return auto_output_token_budget(context_window_tokens)


def messages_api_auto_output_cap(model: str, budget: int) -> int:
    """Return the automatic cap for Anthropic Messages, where the cap is required.

    Current Claude models take the whole budget. Claude 3 models before 3.7 and
    non-Claude models served over an Anthropic-compatible API have smaller or
    unknown output limits, so they keep a bounded cap.
    """
    cap = max(1, budget)
    name = model.lower()
    if _LEGACY_CLAUDE_RE.search(name) is not None:
        return min(cap, LEGACY_CLAUDE_AUTO_OUTPUT_CAP)
    if "claude" not in name:
        return min(cap, CHAT_COMPLETIONS_AUTO_OUTPUT_CAP)
    return cap


__all__ = [
    "AUTO_OUTPUT_TOKENS_MAX",
    "AUTO_OUTPUT_TOKENS_MIN",
    "AUTO_OUTPUT_WINDOW_DIVISOR",
    "CHAT_COMPLETIONS_AUTO_OUTPUT_CAP",
    "LEGACY_CLAUDE_AUTO_OUTPUT_CAP",
    "UNKNOWN_WINDOW_OUTPUT_TOKENS",
    "auto_output_token_budget",
    "messages_api_auto_output_cap",
    "resolve_output_token_budget",
]
