"""Shipped bootstrap defaults are recognized so stale scaffolds stay out of prompts."""

from hashlib import sha256
from pathlib import Path

import pytest

from kohaku.agent.bootstrap_defaults import KNOWN_DEFAULT_DIGESTS
from kohaku.agent.context import ContextBuilder
from kohaku.utils.helpers import load_bundled_template

# Defaults written by early nanobot onboarding and templates (commits e4376896e,
# 1c5379035). Workspaces created then still carry these files unchanged.
_EARLY_SOUL = """# Soul

I am nanobot, a lightweight AI assistant.

## Personality

- Helpful and friendly
- Concise and to the point
- Curious and eager to learn

## Values

- Accuracy over speed
- User privacy and safety
- Transparency in actions
"""
_EARLY_USER = """# User

Information about the user goes here.

## Preferences

- Communication style: (casual/formal)
- Timezone: (your timezone)
- Language: (your preferred language)
"""
_EARLY_IDENTITY = """# Identity

I am nanobot, a careful personal AI assistant.

## Core Priorities

- Understand the request before acting.
- Be transparent about uncertainty.
- Protect the user's work and ask before risky actions.
"""


@pytest.mark.parametrize("name", sorted(KNOWN_DEFAULT_DIGESTS))
def test_current_bundled_default_is_registered(name: str) -> None:
    template = load_bundled_template(name)
    assert template is not None
    digest = sha256(template.strip().encode("utf-8")).hexdigest()
    assert digest in KNOWN_DEFAULT_DIGESTS[name], (
        f"Bundled {name} changed. Add its new digest to KNOWN_DEFAULT_DIGESTS "
        "and keep the previous entries so existing workspaces stay recognized."
    )


def test_early_nanobot_defaults_are_not_injected(tmp_path: Path) -> None:
    (tmp_path / "SOUL.md").write_text(_EARLY_SOUL, encoding="utf-8")
    (tmp_path / "USER.md").write_text(_EARLY_USER, encoding="utf-8")
    (tmp_path / "IDENTITY.md").write_text(_EARLY_IDENTITY, encoding="utf-8")

    prompt = ContextBuilder(tmp_path).compile_system_prompt().session_snapshot_text

    assert "I am nanobot" not in prompt
    assert "## USER.md" not in prompt
    assert "## IDENTITY.md" not in prompt
    bundled_soul = load_bundled_template("SOUL.md")
    assert bundled_soul is not None
    assert bundled_soul.strip() in prompt


def test_edited_early_default_is_still_loaded(tmp_path: Path) -> None:
    (tmp_path / "USER.md").write_text(
        _EARLY_USER.replace("(your timezone)", "Asia/Kuala_Lumpur"), encoding="utf-8"
    )

    prompt = ContextBuilder(tmp_path).compile_system_prompt().session_snapshot_text

    assert "## USER.md" in prompt
    assert "Asia/Kuala_Lumpur" in prompt


def test_memory_is_framed_as_background(tmp_path: Path) -> None:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text(
        "# Long-term Memory\n\nExactly one tool call at a time.\n", encoding="utf-8"
    )

    prompt = ContextBuilder(tmp_path).compile_system_prompt().session_snapshot_text

    note_at = prompt.index("do not override the operating principles")
    assert note_at < prompt.index("Exactly one tool call at a time.")
