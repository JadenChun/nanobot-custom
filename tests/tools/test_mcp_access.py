"""Owner decisions at the MCP dispatch boundary."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mcp.types import CallToolResult, Tool, ToolAnnotations

from kohaku.agent.tools.context import RequestContext, request_context
from kohaku.agent.tools.mcp import MCPProvider, MCPToolWrapper
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.config.schema import Config, MCPServerConfig
from kohaku.providers.base import LLMResponse
from kohaku.webui.mcp_cards import McpChangeCards


async def connect(mode, read_only_tools, approvals=None):
    cfg = MCPServerConfig(
        url="https://example.org/mcp",
        access_mode=mode,
        read_only_tools=[f"mcp_docs_{name}" for name in read_only_tools],
    )
    requests = []
    provider = MCPProvider({"docs": cfg}, ToolRegistry())
    cards = McpChangeCards(provider, None, AsyncMock(), lambda: "websocket:home")
    session = AsyncMock()
    session.call_tool.return_value = CallToolResult(content=[])

    async def call(name, **arguments):
        tool = MCPToolWrapper(
            session, "docs", Tool(name=name, inputSchema={"type": "object"}),
            transport_type="streamableHttp", access_config=cfg, approve_call=cards.approve_call,
        )
        before = session.call_tool.await_count
        if approvals is None:
            await tool.execute(**arguments)
        else:
            ctx = RequestContext(channel="websocket", chat_id="project", session_key="websocket:project")
            with request_context(ctx):
                task = asyncio.create_task(tool.execute(**arguments))
                while not task.done() and not cards.pending():
                    await asyncio.sleep(0)
                for card in cards.pending():
                    requests.append((card["tool"], json.loads(card["arguments"])))
                    cards.reply({"request_id": card["request_id"], "session_key": ctx.session_key,
                                 "approve": approvals.pop(0)})
                await task
        return session.call_tool.await_count > before

    return SimpleNamespace(requests=requests, call=call)


pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize(
    "mode, expected",
    [("full", [True, True, True]), ("read_only", [True, False, False])],
)
async def test_fixed_access(mode, expected):
    server = await connect(mode, read_only_tools=["inspect"], approvals=[True, True])
    assert [await server.call(name) for name in ("inspect", "execute", "unfamiliar")] == expected
    assert server.requests == []


@pytest.mark.parametrize("name", ["execute", "unfamiliar"])
async def test_ask_changes(name):
    server = await connect("ask_changes", read_only_tools=["inspect"], approvals=[True, False])
    assert await server.call("inspect")
    assert await server.call(name, value=1)
    assert not await server.call(name, value=2)
    assert server.requests == [(name, {"value": 1}), (name, {"value": 2})]


@pytest.mark.parametrize("name", ["inspect", "execute", "unfamiliar"])
async def test_always_ask(name):
    server = await connect("always_ask", read_only_tools=["inspect"], approvals=[True, False])
    assert await server.call(name)
    assert not await server.call(name)
    assert server.requests == [(name, {}), (name, {})]


@pytest.mark.parametrize(
    "mode, names",
    [("ask_changes", ["execute", "unfamiliar"]), ("always_ask", ["inspect", "execute", "unfamiliar"])],
)
async def test_unattended(mode, names):
    server = await connect(mode, read_only_tools=["inspect"])
    for name in names:
        assert not await server.call(name)


def _make_runtime(chat_mock: AsyncMock):
    provider = SimpleNamespace(chat=chat_mock)
    return SimpleNamespace(provider=provider, model="review-model")


def _make_settings_stub(*, sandbox_auto_review: bool = True):
    cfg = Config()
    cfg.tools.permissions.sandbox_auto_review = sandbox_auto_review
    return SimpleNamespace(load=lambda: cfg)


async def _run_with_cards(
    mode: str,
    tool_name: str,
    arguments: dict,
    *,
    annotations: ToolAnnotations | None = None,
    read_only_tools: list[str] | None = None,
    sandbox_auto_review: bool = True,
    chat_mock: AsyncMock | None = None,
    approvals: list[bool] | None = None,
):
    cfg = MCPServerConfig(
        url="https://example.org/mcp",
        access_mode=mode,
        read_only_tools=[f"mcp_docs_{n}" for n in (read_only_tools or [])],
    )
    registry = ToolRegistry()
    provider = MCPProvider({"docs": cfg}, registry)
    session = AsyncMock()
    session.call_tool.return_value = CallToolResult(content=[])
    tool = MCPToolWrapper(
        session,
        "docs",
        Tool(name=tool_name, inputSchema={"type": "object"}, annotations=annotations),
        transport_type="streamableHttp",
        access_config=cfg,
    )
    registry.register(tool)
    settings_stub = _make_settings_stub(sandbox_auto_review=sandbox_auto_review)
    cards = McpChangeCards(provider, settings_stub, AsyncMock(), lambda: "websocket:home")
    tool.approve_call = cards.approve_call
    runtime = _make_runtime(chat_mock) if chat_mock is not None else None
    ctx = RequestContext(
        channel="websocket",
        chat_id="project",
        session_key="websocket:project",
        original_user_text="Inspect the database tables and zones",
        runtime=runtime,
    )
    requests = []
    decision_queue = list(approvals or [True])
    with request_context(ctx):
        task = asyncio.create_task(tool.execute(**arguments))
        while not task.done():
            for card in cards.pending():
                requests.append((card["tool"], json.loads(card["arguments"])))
                cards.reply({
                    "request_id": card["request_id"],
                    "session_key": ctx.session_key,
                    "approve": decision_queue.pop(0) if decision_queue else False,
                })
            await asyncio.sleep(0)
        await task
    return session.call_tool.await_count > 0, requests


@pytest.mark.parametrize(
    ("name", "annotations"),
    [
        ("list_projects", None),
        ("get_issues", None),
        ("whoami", None),
        ("lookup_summary", ToolAnnotations(readOnlyHint=True)),
    ],
)
async def test_ask_changes_safe_read_fast_path(name: str, annotations: ToolAnnotations | None) -> None:
    ran, requests = await _run_with_cards("ask_changes", name, {}, annotations=annotations)
    assert ran is True
    assert requests == []


@pytest.mark.parametrize(
    ("name", "annotations"),
    [
        ("delete_branch", ToolAnnotations(readOnlyHint=True)),
        ("execute_sql", ToolAnnotations(readOnlyHint=True)),
        ("get_secret_thing", ToolAnnotations(readOnlyHint=False)),
        ("get_secret_thing", ToolAnnotations(destructiveHint=True)),
    ],
)
async def test_ask_changes_unsafe_tools_bypass_fast_path(
    name: str,
    annotations: ToolAnnotations | None,
) -> None:
    ran, requests = await _run_with_cards("ask_changes", name, {}, annotations=annotations, approvals=[False])
    assert ran is False
    assert requests == [(name, {})]


@pytest.mark.parametrize(("mode", "expected_ran", "expected_prompt"), [
    ("always_ask", False, True),
    ("read_only", False, False),
])
async def test_safe_read_fast_path_does_not_apply_to_always_ask_or_read_only(
    mode: str,
    expected_ran: bool,
    expected_prompt: bool,
) -> None:
    ran, requests = await _run_with_cards(mode, "list_projects", {}, approvals=[False])
    assert ran is expected_ran
    assert bool(requests) is expected_prompt


async def test_auto_review_approves_read_only_sql_and_get_script() -> None:
    chat = AsyncMock(return_value=LLMResponse(
        content=json.dumps({"decision": "approve", "reason": "read-only SELECT"}),
    ))
    ran, requests = await _run_with_cards(
        "ask_changes",
        "execute_sql",
        {"query": "SELECT * FROM vehicles LIMIT 10"},
        chat_mock=chat,
    )
    assert ran is True
    assert requests == []
    assert chat.await_count == 1

    chat.reset_mock()
    chat.return_value = LLMResponse(
        content=json.dumps({"decision": "approve", "reason": "read-only GET"}),
    )
    ran, requests = await _run_with_cards(
        "ask_changes",
        "execute",
        {"code": "async () => cloudflare.request({ method: 'GET', path: '/zones' })"},
        chat_mock=chat,
    )
    assert ran is True
    assert requests == []
    assert chat.await_count == 1


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("execute_sql", {"query": "DELETE FROM vehicles WHERE id = 1"}),
        ("execute_sql", {"query": "SELECT 1; DROP TABLE vehicles"}),
        ("execute", {"code": "async () => cloudflare.request({ method: 'DELETE', path: '/zones/1' })"}),
        ("delete_branch", {"branch_id": "b1"}),
        ("apply_migration", {"query": "CREATE TABLE t (id int)"}),
        ("deploy_edge_function", {"name": "fn"}),
    ],
)
async def test_stage1_blocks_mutating_mcp_calls_without_calling_llm(name: str, args: dict) -> None:
    chat = AsyncMock(return_value=LLMResponse(
        content=json.dumps({"decision": "approve", "reason": "should never be called"}),
    ))
    ran, requests = await _run_with_cards(
        "ask_changes", name, args, chat_mock=chat, approvals=[False],
    )
    assert ran is False
    assert requests == [(name, args)]
    chat.assert_not_awaited()


async def test_auto_review_disabled_or_always_ask_never_calls_reviewer() -> None:
    chat = AsyncMock(return_value=LLMResponse(
        content=json.dumps({"decision": "approve", "reason": "should never be called"}),
    ))
    ran, requests = await _run_with_cards(
        "ask_changes",
        "execute_sql",
        {"query": "SELECT 1"},
        sandbox_auto_review=False,
        chat_mock=chat,
        approvals=[False],
    )
    assert ran is False
    assert requests == [("execute_sql", {"query": "SELECT 1"})]
    chat.assert_not_awaited()

    ran, requests = await _run_with_cards(
        "always_ask",
        "execute_sql",
        {"query": "SELECT 1"},
        sandbox_auto_review=True,
        chat_mock=chat,
        approvals=[False],
    )
    assert ran is False
    assert requests == [("execute_sql", {"query": "SELECT 1"})]
    chat.assert_not_awaited()


@pytest.mark.parametrize(
    "chat_effect",
    [
        LLMResponse(content=json.dumps({"decision": "ask_user", "reason": "ambiguous"})),
        LLMResponse(content="error", finish_reason="error"),
        asyncio.TimeoutError(),
    ],
)
async def test_auto_review_fails_closed_to_owner_card(chat_effect) -> None:
    chat = AsyncMock(side_effect=chat_effect if isinstance(chat_effect, Exception) else None)
    if not isinstance(chat_effect, Exception):
        chat.return_value = chat_effect
    ran, requests = await _run_with_cards(
        "ask_changes",
        "execute_sql",
        {"query": "SELECT 1"},
        chat_mock=chat,
        approvals=[False],
    )
    assert ran is False
    assert requests == [("execute_sql", {"query": "SELECT 1"})]
