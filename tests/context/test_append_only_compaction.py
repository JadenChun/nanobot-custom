"""Tests for Phase 2 append-only tiered compaction checkpoints and prefix preservation."""

from __future__ import annotations

from typing import Any

import pytest

from kohaku.agent.loop import AgentLoop
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import TurnRequest
from kohaku.config.schema import Config, SourceCompactionConfig
from kohaku.providers.base import LLMProvider, LLMResponse
from kohaku.session.summary import (
    COMPACTION_SUMMARY_HEADINGS,
    append_summary_segment,
    can_append_summary_segment,
    compaction_summary_prompt,
    conversation_summary_block,
    count_summary_segments,
    split_summary_segments,
)
from tests.agent.test_migration_source_engine import upgrade


def _canonical_summary(label: str) -> str:
    return "\n\n".join(
        f"{heading}\n{label} details for section {idx + 1}."
        for idx, heading in enumerate(COMPACTION_SUMMARY_HEADINGS)
    )


class _RecordingCompactionProvider(LLMProvider):
    """Offline provider recording compaction prompts and returning deterministic summaries."""

    def __init__(self) -> None:
        super().__init__(provider_name="synthetic")
        self.compaction_prompts: list[str] = []
        self._compaction_counter = 0

    def get_default_model(self) -> str:
        return "synthetic-model"

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        first = str(messages[0].get("content", "")) if messages else ""
        if first.startswith("Summarize historical evidence"):
            self.compaction_prompts.append(first)
            self._compaction_counter += 1
            if "Append-only update mode" in first:
                text = f"- Delta update #{self._compaction_counter}: verified new turns."
            else:
                text = _canonical_summary(f"Rollup #{self._compaction_counter}")
            return LLMResponse(content=text, finish_reason="stop")
        return LLMResponse(content="Acknowledged.", finish_reason="stop")


async def _turn(loop: AgentLoop, key: str, text: str) -> str:
    result = await loop.execute_turn(TurnRequest(content=text, session_key=key))
    assert result.error is None, result.error
    return result.content


def _seed_canonical(loop: AgentLoop, key: str) -> Any:
    session = loop.sessions.get_or_create(key)
    session.add_message("user", "Initial question about architecture.")
    session.add_message("assistant", "Initial analysis completed.")
    loop.sessions.save(session)
    return upgrade(loop, key)


def test_append_summary_segment_preserves_byte_identical_rendered_prefix() -> None:
    seg1 = _canonical_summary("Segment 1")
    block1 = conversation_summary_block(seg1)

    combined2 = append_summary_segment(seg1, "- Added read_history_span tool.")
    assert combined2 is not None
    assert count_summary_segments(combined2) == 2
    assert len(split_summary_segments(combined2)) == 2

    block2 = conversation_summary_block(combined2)
    expected_prefix_1 = block1.removesuffix("\n</conversation_summary>")
    assert block2.startswith(expected_prefix_1)
    assert "### Checkpoint Update 2" in block2

    combined3 = append_summary_segment(combined2, "- Verified 138 tests passing.")
    assert combined3 is not None
    assert count_summary_segments(combined3) == 3

    block3 = conversation_summary_block(combined3)
    expected_prefix_2 = block2.removesuffix("\n</conversation_summary>")
    assert block3.startswith(expected_prefix_2)
    assert "### Checkpoint Update 3" in block3


def test_can_append_summary_segment_enforces_limits_and_canonical_headings() -> None:
    seg1 = _canonical_summary("Base")
    assert can_append_summary_segment(None) is False
    assert can_append_summary_segment("plain non-canonical summary") is False
    assert can_append_summary_segment(seg1, max_segments=1) is False
    assert can_append_summary_segment(seg1, max_segments=3) is True
    assert can_append_summary_segment(seg1, max_chars=len(seg1) + 100) is False

    seg2 = append_summary_segment(seg1, "Delta 2")
    assert seg2 is not None
    assert can_append_summary_segment(seg2, max_segments=2) is False
    assert can_append_summary_segment(seg2, max_segments=3) is True

    assert append_summary_segment(seg1, "x" * 500, max_chars=len(seg1) + 10) is None
    assert compaction_summary_prompt(append_delta=True).startswith("Summarize historical evidence")
    assert "Append-only update mode" in compaction_summary_prompt(append_delta=True)
    assert "Append-only update mode" not in compaction_summary_prompt(append_delta=False)


def test_source_compaction_config_max_append_segments_validation() -> None:
    default_cfg = SourceCompactionConfig()
    assert default_cfg.max_append_segments == 3

    camel_cfg = SourceCompactionConfig.model_validate({"maxAppendSegments": 5})
    assert camel_cfg.max_append_segments == 5

    with pytest.raises(ValueError, match="Specify only one"):
        SourceCompactionConfig.model_validate(
            {"max_append_segments": 2, "maxAppendSegments": 3}
        )

    with pytest.raises(ValueError):
        SourceCompactionConfig(max_append_segments=0)


async def test_multi_compaction_appends_until_limit_then_rolls_up(tmp_path) -> None:
    cfg = Config()
    cfg.agents.defaults.workspace = str(tmp_path)
    cfg.agents.defaults.model = "synthetic-model"
    cfg.agents.defaults.context_window_tokens = 32_000
    cfg.agents.defaults.max_tokens = 1_024
    cfg.agents.defaults.source_compaction.max_append_segments = 3

    provider = _RecordingCompactionProvider()
    loop = AgentLoop.from_config(cfg, tool_registry=ToolRegistry(), provider=provider)
    key = "cli:append-only-tier"
    try:
        backend = _seed_canonical(loop, key)

        # Compaction #1 -> base 1-segment canonical checkpoint
        assert await _turn(loop, key, "/compact") == "Session compacted."
        cp1 = backend.source.load_source_snapshot(key).checkpoint
        assert cp1 is not None
        assert count_summary_segments(cp1["summary"]) == 1
        assert "Append-only update mode" not in provider.compaction_prompts[0]

        # Turn 2 + Compaction #2 -> appends segment 2 while keeping segment 1 byte-identical
        await _turn(loop, key, "Turn 2 request")
        assert await _turn(loop, key, "/compact") == "Session compacted."
        cp2 = backend.source.load_source_snapshot(key).checkpoint
        assert cp2 is not None
        assert count_summary_segments(cp2["summary"]) == 2
        assert cp2["summary"].startswith(cp1["summary"])
        assert "Append-only update mode" in provider.compaction_prompts[1]

        # Turn 3 + Compaction #3 -> appends segment 3 while keeping segments 1-2 byte-identical
        await _turn(loop, key, "Turn 3 request")
        assert await _turn(loop, key, "/compact") == "Session compacted."
        cp3 = backend.source.load_source_snapshot(key).checkpoint
        assert cp3 is not None
        assert count_summary_segments(cp3["summary"]) == 3
        assert cp3["summary"].startswith(cp2["summary"])
        assert "Append-only update mode" in provider.compaction_prompts[2]

        # Turn 4 + Compaction #4 -> hits max_append_segments=3, rolls up cleanly back to 1 segment
        await _turn(loop, key, "Turn 4 request")
        assert await _turn(loop, key, "/compact") == "Session compacted."
        cp4 = backend.source.load_source_snapshot(key).checkpoint
        assert cp4 is not None
        assert count_summary_segments(cp4["summary"]) == 1
        assert "Rollup #4" in cp4["summary"]
        assert "Append-only update mode" not in provider.compaction_prompts[3]
    finally:
        await loop.aclose()


async def test_max_append_segments_one_forces_full_rollup_every_compaction(tmp_path) -> None:
    cfg = Config()
    cfg.agents.defaults.workspace = str(tmp_path)
    cfg.agents.defaults.model = "synthetic-model"
    cfg.agents.defaults.context_window_tokens = 32_000
    cfg.agents.defaults.max_tokens = 1_024
    cfg.agents.defaults.source_compaction.max_append_segments = 1

    provider = _RecordingCompactionProvider()
    loop = AgentLoop.from_config(cfg, tool_registry=ToolRegistry(), provider=provider)
    key = "cli:rollup-only"
    try:
        backend = _seed_canonical(loop, key)
        assert await _turn(loop, key, "/compact") == "Session compacted."
        await _turn(loop, key, "Turn 2")
        assert await _turn(loop, key, "/compact") == "Session compacted."

        cp2 = backend.source.load_source_snapshot(key).checkpoint
        assert cp2 is not None
        assert count_summary_segments(cp2["summary"]) == 1
        assert "Rollup #2" in cp2["summary"]
        assert all("Append-only update mode" not in p for p in provider.compaction_prompts)
    finally:
        await loop.aclose()
