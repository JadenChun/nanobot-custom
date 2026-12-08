"""Hard finalized-request limits for memory archive calls."""

from __future__ import annotations

import pytest

from kohaku.agent.memory import MemoryArchiver, MemoryStore
from kohaku.providers.base import (
    GenerationSettings,
    LLMProvider,
    LLMResponse,
)
from kohaku.providers.native_compaction import NativeCompaction
from kohaku.providers.request_budget import FinalizedRequestBudgetExceeded
from kohaku.utils.llm_runtime import LLMRuntime


class _ArchiveProvider(LLMProvider):
    def __init__(self, response: LLMResponse | BaseException) -> None:
        super().__init__(provider_name="archive-fixture")
        self.response = response
        self.contexts = []

    def get_default_model(self) -> str:
        return "archive-model"

    def accepts_native_compaction(
        self,
        compaction: NativeCompaction,
        model: str | None = None,
    ) -> bool:
        return compaction.matches(
            provider="archive-fixture",
            model=model or self.get_default_model(),
        )

    async def chat(self, **_kwargs) -> LLMResponse:
        raise AssertionError("archive calls must retain their provider context")

    async def chat_with_context(self, *, provider_context, **_kwargs) -> LLMResponse:
        self.contexts.append(provider_context)
        if isinstance(self.response, BaseException):
            raise self.response
        return self.response


def _runtime(provider: LLMProvider) -> LLMRuntime:
    return LLMRuntime(
        provider,
        "archive-model",
        GenerationSettings(max_tokens=64),
        4_096,
    )


def _compaction(provider: str = "archive-fixture", model: str = "archive-model") -> NativeCompaction:
    return NativeCompaction(
        provider=provider,
        model=model,
        items=({"type": "compaction", "encrypted_content": "opaque"},),
    )


@pytest.mark.asyncio
async def test_native_memory_archive_carries_hard_limits(tmp_path) -> None:
    provider = _ArchiveProvider(LLMResponse(content="archived evidence"))
    archiver = MemoryArchiver(MemoryStore(tmp_path), lambda **_kwargs: [], lambda: [])
    item = _compaction()

    summary = await archiver.archive(
        [{"role": "user", "content": "evidence"}],
        runtime=_runtime(provider),
        session_key="memory:fixture",
        history=[{"role": "system", "content": "system"}],
        request_tools=[],
        native_compaction=item,
    )

    assert summary == "archived evidence"
    context = provider.contexts[0]
    assert context.native_compaction == item
    assert context.conversation_state is None
    assert context.request_limits is not None
    assert context.request_limits.total_tokens == 4_096
    assert context.request_limits.completion_reserve_tokens == 64


@pytest.mark.asyncio
async def test_native_memory_archive_leaves_fit_to_the_finalized_request_budget(tmp_path) -> None:
    provider = _ArchiveProvider(FinalizedRequestBudgetExceeded())
    store = MemoryStore(tmp_path)
    archiver = MemoryArchiver(store, lambda **_kwargs: [], lambda: [])

    summary = await archiver.archive(
        [{"role": "user", "content": "evidence"}],
        runtime=_runtime(provider),
        session_key="memory:fixture",
        history=[{"role": "system", "content": "system"}],
        request_tools=[],
        native_compaction=_compaction(),
    )

    # The item reached dispatch (no local size guess). The leaf's rejection must
    # not leave the range un-archived, so a bounded raw checkpoint replaces it.
    assert summary is not None and summary.startswith("[RAW]")
    assert len(provider.contexts) == 1
    assert provider.contexts[0].native_compaction is not None
    assert "evidence" in store.history_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "item",
    [_compaction("another-provider"), _compaction(model="another-model")],
    ids=["other_provider", "other_model"],
)
async def test_memory_archive_rebuilds_a_mismatched_item_as_a_portable_request(
    tmp_path, item,
) -> None:
    provider = _ArchiveProvider(LLMResponse(content="archived evidence"))
    archiver = MemoryArchiver(MemoryStore(tmp_path), lambda **_kwargs: [], lambda: [])
    history = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "evidence"},
    ]

    summary = await archiver.archive(
        [{"role": "user", "content": "evidence"}],
        runtime=_runtime(provider),
        session_key="memory:fixture",
        history=history,
        request_tools=[],
        native_compaction=item,
    )

    assert summary == "archived evidence"
    assert len(provider.contexts) == 1
    assert provider.contexts[0].native_compaction is None
    assert provider.contexts[0].conversation_state is None


@pytest.mark.asyncio
async def test_memory_final_budget_rejection_falls_back_to_a_raw_checkpoint(tmp_path) -> None:
    provider = _ArchiveProvider(FinalizedRequestBudgetExceeded())
    store = MemoryStore(tmp_path)
    archiver = MemoryArchiver(store, lambda **_kwargs: [], lambda: [])

    summary = await archiver.archive(
        [{"role": "user", "content": "evidence"}],
        runtime=_runtime(provider),
        session_key="memory:fixture",
        history=[{"role": "system", "content": "system"}],
        request_tools=[],
    )

    assert summary is not None and summary.startswith("[RAW]")
    assert len(provider.contexts) == 1
    assert "evidence" in store.history_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_mismatched_item_with_an_oversized_portable_request_is_raw_archived(
    tmp_path,
) -> None:
    provider = _ArchiveProvider(LLMResponse(content="never requested"))
    store = MemoryStore(tmp_path)
    archiver = MemoryArchiver(store, lambda **_kwargs: [], lambda: [])
    source = [{"role": "user", "content": "evidence " + "x " * 6_000}]

    summary = await archiver.archive(
        source,
        runtime=_runtime(provider),
        session_key="memory:fixture",
        history=[{"role": "system", "content": "system"}, *source],
        request_tools=[],
        input_token_budget=1_000,
        native_compaction=_compaction("another-provider"),
    )

    # The item is opaque here and the portable request cannot fit: the range must
    # still be checkpointed instead of being retried on every trigger.
    assert summary is not None and summary.startswith("[RAW]")
    assert provider.contexts == []
    assert "evidence" in store.history_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_non_positive_input_budget_is_raw_archived(tmp_path) -> None:
    provider = _ArchiveProvider(LLMResponse(content="never requested"))
    store = MemoryStore(tmp_path)
    archiver = MemoryArchiver(store, lambda **_kwargs: [], lambda: [])

    summary = await archiver.archive(
        [{"role": "user", "content": "evidence"}],
        runtime=_runtime(provider),
        session_key="memory:fixture",
        history=[{"role": "system", "content": "system"}],
        request_tools=[],
        input_token_budget=0,
    )

    assert summary is not None and summary.startswith("[RAW]")
    assert provider.contexts == []
