"""Single-use questions for live WebUI turns. Answers carry no approval authority."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import uuid4

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from kohaku.agent.tools.base import Tool, ToolResult
from kohaku.agent.tools.context import current_request_context
from kohaku.agent.tools.schema import (
    ArraySchema,
    BooleanSchema,
    ObjectSchema,
    StringSchema,
    tool_parameters_schema,
)


class Option(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    label: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=500)
    recommended: bool = False


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=1000)
    options: list[Option] = Field(default_factory=list, max_length=10)
    multiple: bool = False
    allow_custom: bool = True

    def accepts(self, values: list[str]) -> bool:
        labels = {option.label for option in self.options}
        custom = set(values) - labels
        return (
            len(values) == len(set(values))
            and (self.multiple or len(values) == 1)
            and len(custom) <= int(self.allow_custom or not labels)
            and all(value.strip() and len(value) <= 4000 for value in values)
        )


class PendingQuestion(BaseModel):
    request_id: str
    session_key: str
    questions: list[Question] = Field(min_length=1, max_length=5)


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    request_id: str
    session_key: str
    answers: list[list[str]] | None


_PARAMETERS = tool_parameters_schema(
    questions=ArraySchema(
        ObjectSchema(
            prompt=StringSchema("Question for the user.", min_length=1, max_length=1000),
            options=ArraySchema(
                ObjectSchema(
                    properties={
                        "label": StringSchema("Answer", min_length=1, max_length=200),
                        "description": StringSchema("Explain this option.", max_length=500),
                        "recommended": BooleanSchema(),
                    },
                    required=["label"],
                    additional_properties=False,
                ),
                max_items=10,
                description="Omit for a free-text answer.",
            ),
            multiple=BooleanSchema(description="Allow more than one selection."),
            allow_custom=BooleanSchema(description="Allow a typed alternative. Defaults to true."),
            required=["prompt"],
            additional_properties=False,
        ),
        min_items=1,
        max_items=5,
    ),
    required=["questions"],
)


class AskUserTool(Tool):
    @property
    def name(self) -> str:
        return "ask_user"

    @property
    def parameters(self) -> dict[str, Any]:
        return _PARAMETERS

    @property
    def description(self) -> str:
        return (
            "Ask the WebUI user for missing information or choices and wait for their answers. "
            "Group related questions in one call. Never use this for permission or secrets."
        )

    def __init__(self, invalidate: Callable[[], Awaitable[None]]) -> None:
        self._invalidate = invalidate
        self._pending: dict[str, tuple[PendingQuestion, asyncio.Future[Reply]]] = {}

    async def _notify(self) -> None:
        try:
            await self._invalidate()
        except Exception:
            logger.warning("The gateway could not refresh the list of questions.")

    def pending(self) -> list[dict[str, Any]]:
        return [item.model_dump() for item, future in self._pending.values() if not future.done()]

    def reply(self, payload: dict[str, Any]) -> bool:
        reply = Reply.model_validate(payload)
        pair = self._pending.get(reply.request_id)
        if not pair or pair[1].done() or pair[0].session_key != reply.session_key:
            return False
        item, future = pair
        if reply.answers is not None:
            if len(reply.answers) != len(item.questions) or not all(
                values and question.accepts(values)
                for question, values in zip(item.questions, reply.answers, strict=True)
            ):
                raise ValueError("Invalid answers")
        future.set_result(reply)
        return True

    async def execute(self, **kwargs: Any) -> str:
        ctx = current_request_context()
        if (
            not ctx
            or not ctx.persistent_session
            or not ctx.session_key
            or not ctx.session_key.startswith("websocket:")
            or ctx.channel != "websocket"
        ):
            return ToolResult.error("Ask the user in a normal chat reply on this channel.")
        try:
            item = PendingQuestion(
                request_id=uuid4().hex,
                session_key=ctx.session_key,
                questions=kwargs.get("questions", []),
            )
        except ValidationError:
            return ToolResult.error("Supply 1 to 5 questions with up to 10 options each.")
        if any(len({o.label for o in q.options}) != len(q.options) for q in item.questions):
            return ToolResult.error("Use distinct labels for each option.")
        future: asyncio.Future[Reply] = asyncio.get_running_loop().create_future()
        self._pending[item.request_id] = item, future
        try:
            await self._notify()
            reply = await future
            return json.dumps(
                {"cancelled": reply.answers is None, "answers": reply.answers}, ensure_ascii=False
            )
        finally:
            self._pending.pop(item.request_id, None)
            await self._notify()
