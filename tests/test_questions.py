import asyncio
import json

import pytest

from kohaku.agent.questions import AskUserTool
from kohaku.agent.tools.context import RequestContext, request_context


def owner_context() -> RequestContext:
    return RequestContext(
        channel='websocket',
        chat_id='chat',
        session_key='websocket:chat',
    )


async def wait_for_request(tool: AskUserTool, invalidated: asyncio.Event) -> dict:
    await asyncio.wait_for(invalidated.wait(), timeout=2)
    pending = tool.pending()
    assert len(pending) == 1
    return pending[0]


@pytest.mark.asyncio
async def test_reply_requires_owner_session_and_answers_once():
    invalidated = asyncio.Event()

    async def invalidate() -> None:
        invalidated.set()

    tool = AskUserTool(invalidate)
    with request_context(owner_context()):
        waiting = asyncio.create_task(
            tool.execute(
                questions=[
                    {
                        'prompt': 'Choose a style',
                        'options': [{'label': 'Concise'}, {'label': 'Detailed'}],
                        'allow_custom': False,
                    }
                ]
            )
        )

    request = await wait_for_request(tool, invalidated)
    reply = {
        'request_id': request['request_id'],
        'session_key': request['session_key'],
        'answers': [['Concise']],
    }
    wrong_owner = {**reply, 'session_key': 'websocket:other'}
    assert tool.reply(wrong_owner) is False
    assert tool.reply(reply) is True
    assert tool.reply(reply) is False

    result = json.loads(await waiting)
    assert result == {'cancelled': False, 'answers': [['Concise']]}
    assert tool.pending() == []


@pytest.mark.asyncio
async def test_reply_rejects_an_unknown_choice_when_custom_input_is_disabled():
    invalidated = asyncio.Event()

    async def invalidate() -> None:
        invalidated.set()

    tool = AskUserTool(invalidate)
    with request_context(owner_context()):
        waiting = asyncio.create_task(
            tool.execute(
                questions=[
                    {
                        'prompt': 'Choose a style',
                        'options': [{'label': 'Concise'}],
                        'allow_custom': False,
                    }
                ]
            )
        )

    request = await wait_for_request(tool, invalidated)
    with pytest.raises(ValueError):
        tool.reply(
            {
                'request_id': request['request_id'],
                'session_key': request['session_key'],
                'answers': [['Unlisted style']],
            }
        )

    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert tool.pending() == []


@pytest.mark.asyncio
async def test_cancelling_waiting_task_clears_pending_request():
    invalidated = asyncio.Event()

    async def invalidate() -> None:
        invalidated.set()

    tool = AskUserTool(invalidate)
    with request_context(owner_context()):
        waiting = asyncio.create_task(
            tool.execute(questions=[{'prompt': 'What should we call it?'}])
        )

    await wait_for_request(tool, invalidated)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting

    assert tool.pending() == []
