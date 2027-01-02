"""Foreground read-only exploration tool for the main orchestrator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kohaku.agent.tools.base import Tool
from kohaku.agent.turn import ToolOutcome, TurnContext
from kohaku.harness.claude_sdk import child_harness_parameter
from kohaku.session.harness_binding import ChatHarness

if TYPE_CHECKING:
    from kohaku.agent.delegation import ForegroundAgentManager


class ExploreTool(Tool):
    exposure = "deferred"
    namespace = "delegation"
    search_keywords = ("explore codebase", "search repository", "investigate", "claude_sdk", "coding")
    """Run a focused read-only exploration pass in separate context."""

    @property
    def name(self) -> str:
        return "explore"

    @property
    def read_only(self) -> bool:
        return True

    @property
    def concurrency_safe(self) -> bool:
        return True

    @property
    def description(self) -> str:
        return self._description

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            **self._parameters,
            "properties": {
                **self._parameters["properties"],
                "harness": child_harness_parameter(),
                "preset": {
                    "type": "string",
                    "description": (
                        "Optional configured model preset name to run this role on "
                        "(automatically selects its backend/harness)."
                    ),
                },
                "reasoning_effort": {
                    "type": "string",
                    "description": "Optional reasoning effort override (e.g. low, medium, high, xhigh).",
                },
            },
        }

    _description = (
        "Launch a foreground read-only exploration role for broad or repeated investigation "
        "without filling the main context with raw search history. Use this only when "
        "simple direct read/search tools are insufficient."
    )
    _parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "Specific research task for the exploration role.",
                "minLength": 3,
            },
            "thoroughness": {
                "type": "string",
                "description": "How deep the explore pass should search before reporting back.",
                "enum": ["quick", "medium", "deep"],
                "default": "medium",
            },
            "label": {
                "type": "string",
                "description": "Short title shown in the UI.",
                "maxLength": 60,
            },
            "artifact_references": {
                "type": "array",
                "description": (
                    "Up to 16 unique opaque artifact references (artifact:<32 lowercase hex chars>)."
                ),
                "items": {"type": "string"},
                "maxItems": 16,
            },
        },
        "required": ["task"],
        "additionalProperties": False,
    }

    def __init__(self, manager: ForegroundAgentManager, *, max_iterations: int) -> None:
        self._manager = manager
        self._max_iterations = max_iterations

    async def execute(
        self,
        task: str,
        thoroughness: str = "medium",
        artifact_references: list[str] | None = None,
        harness: ChatHarness = "native",
        preset: str | None = None,
        reasoning_effort: str | None = None,
        label: str | None = None,
        **_: Any,
    ) -> str | ToolOutcome:
        result = await self._manager.run_explore(
            task=task,
            thoroughness=thoroughness,
            max_iterations=self._max_iterations,
            artifact_references=artifact_references,
            harness=harness,
            preset=preset,
            reasoning_effort=reasoning_effort,
            label=label,
        )

        if isinstance(result, ToolOutcome):
            return result

        return self._format_result(result)

    async def execute_with_context(self, context: TurnContext, /, **kwargs: Any) -> str | ToolOutcome:
        result = await self._manager.run_explore(
            task=kwargs.get("task", ""),
            thoroughness=kwargs.get("thoroughness", "medium"),
            max_iterations=self._max_iterations,
            turn_context=context,
            artifact_references=kwargs.get("artifact_references"),
            harness=kwargs.get("harness", "native"),
            preset=kwargs.get("preset"),
            reasoning_effort=kwargs.get("reasoning_effort"),
            label=kwargs.get("label"),
        )
        if isinstance(result, ToolOutcome):
            return result
        return self._format_result(result)

    @staticmethod
    def _format_result(result: dict[str, Any]) -> str:
        """Render normal exploration findings for the outer model."""

        lines: list[str] = ["[Explore Findings]"]
        if child_id := result.get("child_id"):
            lines.append(f"Claude Code child {child_id}")
        if result.get("partial"):
            reason = result.get("stop_reason") or "loop guard"
            lines.append(f"Status: partial ({reason})")
        if summary := result.get("summary"):
            lines.extend(["Summary:", summary])
        findings = result.get("findings") or ()
        if findings:
            lines.append("Findings:")
            lines.extend(f"- {item}" for item in findings)
        references = result.get("references") or ()
        if references:
            lines.append("References:")
            lines.extend(f"- {item}" for item in references)
        open_questions = result.get("open_questions") or ()
        if open_questions:
            lines.append("Open Questions:")
            lines.extend(f"- {item}" for item in open_questions)
        searched_areas = result.get("searched_areas") or ()
        if searched_areas:
            lines.append("Searched Areas:")
            lines.extend(f"- {item}" for item in searched_areas)
        return "\n".join(lines)
