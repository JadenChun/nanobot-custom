"""A turn that runs out of iterations while still progressing gets a fresh budget slice."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

from kohaku.agent.runner import AgentRunner, AgentRunSpec, _IterationBudget
from kohaku.agent.tools.base import Tool
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.providers.base import LLMProvider, LLMResponse, ToolCallRequest
from kohaku.utils.llm_runtime import LLMRuntime


class _StepTool(Tool):
    def __init__(self, results: list[str]) -> None:
        self._results = results
        self.calls = 0

    @property
    def name(self) -> str:
        return "step"

    @property
    def description(self) -> str:
        return "advance one step"

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"n": {"type": "integer"}}}

    async def execute(self, **kwargs: Any) -> str:
        index = min(self.calls, len(self._results) - 1)
        self.calls += 1
        return self._results[index]


def _provider(tool_steps: int) -> MagicMock:
    responses = [
        LLMResponse(
            content="",
            tool_calls=[ToolCallRequest(id=f"c{i}", name="step", arguments={"n": i})],
            usage=None,
        )
        for i in range(tool_steps)
    ]
    responses.append(LLMResponse(content="All done.", tool_calls=[], usage=None))
    provider = MagicMock(spec=LLMProvider)
    provider.chat_with_retry = AsyncMock(side_effect=responses)
    provider.get_default_model.return_value = "test-model"
    return provider


async def _run(provider: MagicMock, tool: Tool, *, size: int, continuations: int):
    registry = ToolRegistry()
    registry.register(tool)
    return await AgentRunner().run(AgentRunSpec(
        initial_messages=[{"role": "user", "content": "Do the long task."}],
        tools=registry,
        runtime=LLMRuntime.capture(provider, "test-model", context_window_tokens=128_000),
        max_iterations=size,
        max_budget_continuations=continuations,
        max_tool_result_chars=16_000,
        finalize_on_max_iterations=False,
    ))


def test_budget_extends_only_while_the_previous_slice_progressed() -> None:
    budget = _IterationBudget(2, 3)
    seen = []
    for iteration in budget:
        seen.append(iteration)
        # Only the first slice makes progress.
        if iteration < 2:
            budget.progress = True
    assert seen == [0, 1, 2, 3]
    assert budget.rounds == 1


def test_budget_never_exceeds_its_continuation_limit() -> None:
    budget = _IterationBudget(2, 2)
    seen = []
    for iteration in budget:
        seen.append(iteration)
        budget.progress = True
    assert seen == list(range(6))
    assert budget.rounds == 2


async def test_progressing_turn_continues_past_its_first_budget() -> None:
    tool = _StepTool([f"step {i}" for i in range(10)])
    provider = _provider(tool_steps=4)

    result = await _run(provider, tool, size=3, continuations=2)

    assert result.stop_reason == "completed"
    assert result.final_content == "All done."
    assert tool.calls == 4
    assert result.policy_metadata["budget_continuations"] == 1
    # The model was told that a new slice started and not to redo work.
    sent = provider.chat_with_retry.await_args_list[3].kwargs["messages"]
    assert any("new budget slice (1/2)" in str(m.get("content")) for m in sent)


async def test_without_continuations_the_budget_is_unchanged() -> None:
    tool = _StepTool([f"step {i}" for i in range(10)])
    provider = _provider(tool_steps=4)

    result = await _run(provider, tool, size=3, continuations=0)

    assert result.stop_reason == "max_iterations"
    assert tool.calls == 3
    assert "budget_continuations" not in result.policy_metadata


async def test_continuations_stop_at_their_limit() -> None:
    tool = _StepTool([f"step {i}" for i in range(20)])
    provider = _provider(tool_steps=12)

    result = await _run(provider, tool, size=2, continuations=2)

    assert result.stop_reason == "max_iterations"
    assert tool.calls == 6
    assert result.policy_metadata["budget_continuations"] == 2
