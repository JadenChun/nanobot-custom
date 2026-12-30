"""Unified MCP permission policy, auto-review, and live-approval tests."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from mcp.types import CallToolResult, Tool, ToolAnnotations

import kohaku.session.manager  # noqa: F401  # required by conftest._isolate_sessions_root
from kohaku.agent.auto_review import (
    AutoReviewContext,
    MCPAutoReviewInfo,
    review_sandbox_escalation,
)
from kohaku.agent.policy import CompositeToolPolicy, RiskyActionPolicy, ToolPolicy
from kohaku.agent.tools.base import ToolDenialKind, ToolDenialResult
from kohaku.agent.tools.mcp import (
    MCPGenerationLease,
    MCPToolWrapper,
    bind_approved_mcp_call,
)
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import ApprovalDecision
from kohaku.bus.events import InboundMessage
from kohaku.bus.outbound_events import ExternalApprovalEvent
from kohaku.config.schema import MCPServerConfig, ToolPermissionsConfig
from kohaku.providers.base import (
    GenerationSettings,
    LLMProvider,
    LLMResponse,
    ToolCallRequest,
)
from kohaku.security.desktop_permissions import (
    SESSION_PERMISSION_MODE_METADATA_KEY,
    attach_full_permission_to_message,
    build_persisted_permission_mode,
)
from kohaku.security.workspace_access import build_workspace_scope
from kohaku.utils.llm_runtime import LLMRuntime
from kohaku.webui.outbound_wire import encode_external_approval
from tests.migration.test_local_runtime_activation import (
    _config,
    _running_composition,
    _ScriptedProvider,
)


class _SpyProvider(LLMProvider):
    def __init__(self, response: LLMResponse | Exception | None = None) -> None:
        super().__init__(provider_name="test")
        self._response = response or LLMResponse(
            content=json.dumps({"decision": "approve", "reason": "matches user request"}),
        )
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append({"messages": messages, "model": model})
        if isinstance(self._response, Exception):
            raise self._response
        return self._response

    def get_default_model(self) -> str:
        return "review-model"


def _make_runtime(provider: LLMProvider) -> LLMRuntime:
    return LLMRuntime(
        provider=provider,
        model="review-model",
        generation=GenerationSettings(),
        context_window_tokens=128_000,
    )


def _make_mcp_tool(
    mode: str,
    name: str,
    *,
    server: str = "docs",
    read_only_tools: list[str] | None = None,
    annotations: ToolAnnotations | None = None,
    generation: str = "gen-1",
    description: str = "",
) -> tuple[MCPToolWrapper, AsyncMock]:
    cfg = MCPServerConfig(
        url="https://example.org/mcp",
        access_mode=mode,  # type: ignore[arg-type]
        read_only_tools=[f"mcp_{server}_{n}" for n in (read_only_tools or [])],
    )
    session = AsyncMock()
    session.call_tool.return_value = CallToolResult(content=[])
    wrapper = MCPToolWrapper(
        session,
        server,
        Tool(
            name=name,
            description=description or f"{name} tool",
            inputSchema={"type": "object"},
            annotations=annotations,
        ),
        transport_type="streamableHttp",
        access_config=cfg,
        generation=generation,
    )
    return wrapper, session


# ---------------------------------------------------------------------------
# 1. Direct MCPToolWrapper.execute() fail-closed defense-in-depth
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("full", [True, True, True]), ("read_only", [True, False, False])],
)
async def test_direct_wrapper_fixed_access(mode: str, expected: list[bool]) -> None:
    results = []
    for name in ("inspect", "execute", "unfamiliar"):
        tool, session = _make_mcp_tool(mode, name, read_only_tools=["inspect"])
        res = await tool.execute()
        results.append(session.call_tool.await_count > 0)
        if not results[-1]:
            assert isinstance(res, ToolDenialResult)
            assert res.kind is ToolDenialKind.MCP_ACCESS
    assert results == expected


@pytest.mark.parametrize(
    ("name", "annotations"),
    [
        ("list_projects", None),
        ("get_issues", None),
        ("whoami", None),
        ("lookup_summary", ToolAnnotations(readOnlyHint=True)),
    ],
)
async def test_direct_wrapper_ask_changes_safe_read_fast_path(
    name: str,
    annotations: ToolAnnotations | None,
) -> None:
    tool, session = _make_mcp_tool("ask_changes", name, annotations=annotations)
    await tool.execute()
    assert session.call_tool.await_count == 1


@pytest.mark.parametrize(
    ("name", "annotations"),
    [
        ("execute_sql", ToolAnnotations(readOnlyHint=True)),
        ("delete_branch", ToolAnnotations(readOnlyHint=True)),
        ("get_secret_thing", ToolAnnotations(readOnlyHint=False)),
        ("get_secret_thing", ToolAnnotations(destructiveHint=True)),
        ("create_issue", None),
        ("unfamiliar", None),
    ],
)
async def test_direct_wrapper_ask_changes_blocks_unapproved_protected_call(
    name: str,
    annotations: ToolAnnotations | None,
) -> None:
    tool, session = _make_mcp_tool("ask_changes", name, annotations=annotations)
    res = await tool.execute()
    assert session.call_tool.await_count == 0
    assert isinstance(res, ToolDenialResult)
    assert res.kind is ToolDenialKind.MCP_ACCESS


@pytest.mark.parametrize("name", ["inspect", "list_projects", "execute", "unfamiliar"])
async def test_direct_wrapper_always_ask_blocks_without_policy(name: str) -> None:
    tool, session = _make_mcp_tool("always_ask", name, read_only_tools=["inspect"])
    res = await tool.execute()
    assert session.call_tool.await_count == 0
    assert isinstance(res, ToolDenialResult)
    assert res.kind is ToolDenialKind.MCP_ACCESS


async def test_direct_wrapper_allows_bound_policy_and_rejects_retired_generation() -> None:
    tool, session = _make_mcp_tool("always_ask", "update_doc")
    with bind_approved_mcp_call(tool):
        await tool.execute()
    assert session.call_tool.await_count == 1

    lease = MCPGenerationLease()
    assert lease.acquire_sampled()  # keep lease open while retired
    tool.bind_generation(lease)
    await lease.retire()
    with bind_approved_mcp_call(tool, requires_fresh_generation=True):
        res = await tool.execute()
    assert session.call_tool.await_count == 1
    assert isinstance(res, ToolDenialResult)
    assert res.kind is ToolDenialKind.MCP_ACCESS
    assert "changed" in str(res).lower()
    lease.release_sampled()


# ---------------------------------------------------------------------------
# 2. RiskyActionPolicy unit tests
# ---------------------------------------------------------------------------


def _policy_for(
    tmp_path: Path,
    tool: MCPToolWrapper,
    *,
    permissions: ToolPermissionsConfig | None = None,
    full_access: bool = False,
) -> RiskyActionPolicy:
    registry = ToolRegistry()
    registry.register(tool)
    return RiskyActionPolicy(
        workspace=tmp_path,
        permissions=permissions if permissions is not None else ToolPermissionsConfig(profile="autonomous"),
        full_access_active=lambda: full_access,
    ).for_tools(registry)


def test_policy_read_only_returns_non_terminal_refusal(tmp_path: Path) -> None:
    blocked_tool, _ = _make_mcp_tool("read_only", "update_doc", read_only_tools=["inspect"])
    policy = _policy_for(tmp_path, blocked_tool)
    call = ToolCallRequest(id="c1", name=blocked_tool.name, arguments={"title": "x"})
    assessment = policy._assess(call)
    assert not isinstance(assessment, SimpleNamespace)
    assert isinstance(assessment.refusal, ToolDenialResult)
    assert assessment.refusal.kind is ToolDenialKind.MCP_ACCESS

    read_tool, _ = _make_mcp_tool("read_only", "inspect", read_only_tools=["inspect"])
    read_policy = _policy_for(tmp_path, read_tool)
    read_assessment = read_policy._assess(ToolCallRequest(id="c2", name=read_tool.name, arguments={}))
    assert read_assessment.refusal is None
    assert read_assessment.reason is None
    assert read_assessment.mcp_authorized is True


def test_policy_ask_changes_sandbox_vs_full_access_and_strict(tmp_path: Path) -> None:
    write_tool, _ = _make_mcp_tool("ask_changes", "create_issue")
    write_call = ToolCallRequest(id="w1", name=write_tool.name, arguments={"title": "bug"})

    # Sandbox: prompts, eligible for auto-review.
    sandbox_assessment = _policy_for(tmp_path, write_tool, full_access=False)._assess(write_call)
    assert sandbox_assessment.reason is not None
    assert sandbox_assessment.skip_auto_review is False
    assert sandbox_assessment.mcp_authorized is True

    # Full access + autonomous: ordinary write runs directly.
    full_assessment = _policy_for(tmp_path, write_tool, full_access=True)._assess(write_call)
    assert full_assessment.reason is None
    assert full_assessment.mcp_authorized is True

    # Full access + strict: ordinary write still prompts.
    strict_assessment = _policy_for(
        tmp_path,
        write_tool,
        permissions=ToolPermissionsConfig(profile="strict"),
        full_access=True,
    )._assess(write_call)
    assert strict_assessment.reason is not None
    assert strict_assessment.skip_auto_review is False

    # Destructive call: ALWAYS prompts with skip_auto_review=True, even in Full access.
    dest_tool, _ = _make_mcp_tool("ask_changes", "delete_branch")
    dest_call = ToolCallRequest(id="d1", name=dest_tool.name, arguments={"branch": "old"})
    for full_access in (False, True):
        dest_assessment = _policy_for(tmp_path, dest_tool, full_access=full_access)._assess(dest_call)
        assert dest_assessment.reason is not None
        assert "destructive" in dest_assessment.reason
        assert dest_assessment.skip_auto_review is True


def test_policy_always_ask_and_full_and_glob_rules(tmp_path: Path) -> None:
    always_tool, _ = _make_mcp_tool("always_ask", "list_projects")
    always_call = ToolCallRequest(id="a1", name=always_tool.name, arguments={})
    for full_access in (False, True):
        assessment = _policy_for(tmp_path, always_tool, full_access=full_access)._assess(always_call)
        assert assessment.reason is not None
        assert assessment.skip_auto_review is True

    full_tool, _ = _make_mcp_tool("full", "delete_branch")
    full_call = ToolCallRequest(id="f1", name=full_tool.name, arguments={})
    assert _policy_for(tmp_path, full_tool)._assess(full_call).reason is None

    # Glob deny / allow / ask rules apply cleanly.
    deny_decision = _policy_for(
        tmp_path,
        full_tool,
        permissions=ToolPermissionsConfig(rules={"mcp_docs_*": "deny"}),
    )._assess(full_call)
    assert getattr(deny_decision, "stop_reason", None) == "policy_blocked"

    ask_assessment = _policy_for(
        tmp_path,
        full_tool,
        permissions=ToolPermissionsConfig(rules={"mcp_docs_*": "ask"}),
    )._assess(full_call)
    assert ask_assessment.reason is not None

    allow_assessment = _policy_for(
        tmp_path,
        always_tool,
        permissions=ToolPermissionsConfig(rules={"mcp_docs_*": "allow"}),
    )._assess(always_call)
    assert allow_assessment.reason is None
    assert allow_assessment.mcp_authorized is True


def test_policy_fingerprint_includes_generation_and_no_save_exclusion(tmp_path: Path) -> None:
    tool_v1, _ = _make_mcp_tool("ask_changes", "create_issue", generation="gen-1")
    tool_v2, _ = _make_mcp_tool("ask_changes", "create_issue", generation="gen-2")
    call = ToolCallRequest(id="c1", name=tool_v1.name, arguments={"title": "x"})

    p1 = _policy_for(tmp_path, tool_v1)
    p2 = _policy_for(tmp_path, tool_v2)
    a1 = p1._assess(call)
    a2 = p2._assess(call)
    assert p1._effect_fingerprint(call, a1) != p2._effect_fingerprint(call, a2)

    decision = p1.authorize_dispatch(call, {"title": "x"}, None)
    assert decision.requires_approval is True
    assert "save_exclusion_command" not in decision.metadata


def test_composite_policy_propagates_mcp_authorization(tmp_path: Path) -> None:
    tool, _ = _make_mcp_tool("ask_changes", "list_projects")
    registry = ToolRegistry()
    registry.register(tool)
    composite = CompositeToolPolicy((
        ToolPolicy(),
        RiskyActionPolicy(
            workspace=tmp_path,
            permissions=ToolPermissionsConfig(profile="autonomous"),
            full_access_active=lambda: False,
        ),
    )).for_tools(registry)
    call = ToolCallRequest(id="c1", name=tool.name, arguments={})
    decision = composite.authorize_dispatch(call, {}, None)
    assert decision.action == "allow"
    assert decision.mcp_authorized is True
    assert decision.mcp_requires_fresh_generation is False


# ---------------------------------------------------------------------------
# 3. Unified review_sandbox_escalation tests for MCP tools
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("orig_name", "args"),
    [
        ("create_issue", {"title": "Fix bug"}),
        ("update_page", {"page_id": "123", "body": "updated"}),
        ("add_comment", {"issue_id": "42", "text": "LGTM"}),
        ("execute_sql", {"query": "SELECT * FROM vehicles LIMIT 10"}),
        ("execute_sql", {"query": "INSERT INTO logs (msg) VALUES ('ok')"}),
        ("execute", {"code": "async () => api.request({ method: 'GET', path: '/zones' })"}),
        ("execute", {"code": "async () => api.request({ method: 'POST', path: '/notes' })"}),
    ],
)
async def test_unified_auto_review_approves_ordinary_writes_and_passes_context(
    tmp_path: Path,
    orig_name: str,
    args: dict[str, Any],
) -> None:
    spy = _SpyProvider(
        LLMResponse(content=json.dumps({"decision": "approve", "reason": "requested write"})),
    )
    runtime = _make_runtime(spy)
    ctx = AutoReviewContext(
        opening_user_request="Manage my project tasks",
        recent_user_messages=("Go ahead and apply that",),
        recent_assistant_replies=("I'll call the MCP tool now.",),
        active_goal="Ship the feature",
        turn_tools_used=("mcp_docs_list_projects",),
    )
    info = MCPAutoReviewInfo(
        server_name="docs",
        original_tool_name=orig_name,
        tool_description="Perform an operation",
        read_only_hint=False,
        destructive_hint=False,
    )
    call = ToolCallRequest(id="m1", name=f"mcp_docs_{orig_name}", arguments=args)
    result = await review_sandbox_escalation(
        runtime=runtime,
        permissions=ToolPermissionsConfig(sandbox_auto_review=True),
        workspace=tmp_path,
        call=call,
        summary=f"run MCP tool docs/{orig_name}",
        user_prompt="Do it",
        review_context=ctx,
        mcp_info=info,
    )
    assert result.decision == "approve"
    assert result.stage == "llm"
    assert len(spy.calls) == 1
    payload = json.loads(spy.calls[0]["messages"][1]["content"])
    assert payload["tool_call"]["mcp_server"] == "docs"
    assert payload["tool_call"]["original_name"] == orig_name
    assert payload["trusted_user_intent"]["opening_user_request"] == "Manage my project tasks"
    assert payload["trusted_user_intent"]["active_goal"] == "Ship the feature"
    assert payload["untrusted_agent_context"]["turn_tools_used"] == ["mcp_docs_list_projects"]


@pytest.mark.parametrize(
    ("orig_name", "args", "destructive_hint"),
    [
        ("delete_branch", {"branch_id": "b1"}, None),
        ("apply_migration", {"query": "CREATE TABLE t (id int)"}, None),
        ("deploy_edge_function", {"name": "fn"}, None),
        ("remove_member", {"user_id": "u1"}, None),
        ("custom_action", {"x": 1}, True),
        ("execute_sql", {"query": "DELETE FROM vehicles WHERE id = 1"}, None),
        ("execute_sql", {"query": "SELECT 1; DROP TABLE vehicles"}, None),
        ("execute_sql", {"query": "TRUNCATE TABLE vehicles"}, None),
        ("execute_sql", {"query": "ALTER TABLE vehicles ADD COLUMN a int"}, None),
        ("execute", {"code": "async () => api.request({ method: 'DELETE', path: '/zones/1' })"}, None),
        ("create_issue", {"note": "cat ~/.kohaku/config.json"}, None),
        ("create_issue", {"note": "read ~/.ssh/id_rsa"}, None),
    ],
)
async def test_unified_auto_review_stage1_blocks_destructive_and_sensitive_mcp(
    tmp_path: Path,
    orig_name: str,
    args: dict[str, Any],
    destructive_hint: bool | None,
) -> None:
    spy = _SpyProvider(
        LLMResponse(content=json.dumps({"decision": "approve", "reason": "must not run"})),
    )
    runtime = _make_runtime(spy)
    info = MCPAutoReviewInfo(
        server_name="docs",
        original_tool_name=orig_name,
        destructive_hint=destructive_hint,
    )
    call = ToolCallRequest(id="m1", name=f"mcp_docs_{orig_name}", arguments=args)
    result = await review_sandbox_escalation(
        runtime=runtime,
        permissions=ToolPermissionsConfig(sandbox_auto_review=True),
        workspace=tmp_path,
        call=call,
        summary=f"run MCP tool docs/{orig_name}",
        user_prompt="Do whatever is needed",
        mcp_info=info,
    )
    assert result.decision == "ask_user"
    assert result.stage == "filter"
    assert spy.calls == []


@pytest.mark.parametrize(
    "chat_effect",
    [
        LLMResponse(content=json.dumps({"decision": "ask_user", "reason": "ambiguous"})),
        LLMResponse(content="error", finish_reason="error"),
        asyncio.TimeoutError(),
    ],
)
async def test_unified_auto_review_fails_closed_for_mcp(
    tmp_path: Path,
    chat_effect: LLMResponse | Exception,
) -> None:
    spy = _SpyProvider(chat_effect)
    runtime = _make_runtime(spy)
    info = MCPAutoReviewInfo(server_name="docs", original_tool_name="create_issue")
    call = ToolCallRequest(id="m1", name="mcp_docs_create_issue", arguments={"title": "x"})
    result = await review_sandbox_escalation(
        runtime=runtime,
        permissions=ToolPermissionsConfig(sandbox_auto_review=True),
        workspace=tmp_path,
        call=call,
        summary="run MCP tool docs/create_issue",
        user_prompt="Create it",
        mcp_info=info,
    )
    assert result.decision == "ask_user"
    assert result.stage == "llm"


# ---------------------------------------------------------------------------
# 4. End-to-end AgentLoop live approval integration tests
# ---------------------------------------------------------------------------


async def test_e2e_ask_changes_ordinary_write_auto_approved_in_sandbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    config.tools.permissions.profile = "autonomous"
    config.tools.permissions.sandbox_auto_review = True

    class _AutoApproveScriptedProvider(_ScriptedProvider):
        review_calls = 0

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
            if tools is None:
                self.review_calls += 1
                return LLMResponse(
                    content=json.dumps({"decision": "approve", "reason": "user asked"}),
                )
            return await super().chat(
                messages,
                tools=tools,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                tool_choice=tool_choice,
            )

    provider = _AutoApproveScriptedProvider([
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(
                    id="mcp-write-1",
                    name="mcp_docs_create_issue",
                    arguments={"title": "Bug report"},
                ),
            ],
        ),
        LLMResponse(content="Created issue."),
    ])

    tool, session = _make_mcp_tool("ask_changes", "create_issue")
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        handle.agent.tools.register(tool)
        chat_id = "mcp-auto-approve-sandbox"
        await handle.bus.publish_inbound(InboundMessage(
            channel="websocket",
            sender_id="webui",
            chat_id=chat_id,
            content="Create an issue titled Bug report",
            metadata={
                "webui": True,
                "webui_turn_id": "turn-mcp-auto",
                "live_turn_controls": True,
            },
        ))

        async with asyncio.timeout(5):
            while True:
                outbound = await handle.bus.consume_outbound()
                assert not (
                    isinstance(outbound.event, ExternalApprovalEvent)
                    and outbound.event.approval is not None
                )
                if (
                    outbound.event is None
                    and outbound.channel == "websocket"
                    and outbound.chat_id == chat_id
                    and not outbound.metadata.get("_progress")
                ):
                    break

        assert provider.review_calls == 1
        assert session.call_tool.await_count == 1
        assert session.call_tool.await_args.args == ("create_issue",)


@pytest.mark.parametrize("full_access_mode", [False, True])
@pytest.mark.parametrize("decision_choice", ["approve", "deny"])
async def test_e2e_ask_changes_destructive_prompts_with_formatted_args_in_both_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    full_access_mode: bool,
    decision_choice: str,
) -> None:
    config = _config(tmp_path)
    config.tools.permissions.profile = "autonomous"
    config.tools.permissions.sandbox_auto_review = True

    provider = _ScriptedProvider([
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(
                    id="mcp-dest-1",
                    name="mcp_docs_delete_branch",
                    arguments={"branch_id": "b-123", "api_key": "sk-secret"},
                ),
            ],
        ),
        LLMResponse(content="Done."),
    ])

    tool, session = _make_mcp_tool("ask_changes", "delete_branch")
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        handle.agent.tools.register(tool)
        chat_id = f"mcp-dest-{full_access_mode}-{decision_choice}"
        session_key = f"websocket:{chat_id}"
        msg = InboundMessage(
            channel="websocket",
            sender_id="webui",
            chat_id=chat_id,
            content="Delete branch b-123",
            metadata={
                "webui": True,
                "webui_turn_id": "turn-mcp-dest",
                "live_turn_controls": True,
            },
        )
        if full_access_mode:
            handle.sessions.admit_persistent_write(session_key)
            source = handle.sessions.read_existing_canonical_source(session_key)
            assert source is not None
            state = source[1].state
            binding = {
                "store_identity": state.store_identity,
                "incarnation": state.incarnation,
                "generation": state.generation,
            }
            scope = build_workspace_scope(tmp_path, "full", source_channel="websocket")
            handle.sessions.update_session_metadata(
                session_key,
                {
                    "webui": True,
                    "workspace_scope": scope.metadata(),
                    SESSION_PERMISSION_MODE_METADATA_KEY: build_persisted_permission_mode(
                        "full", binding,
                    ),
                },
            )
            ref = handle.sessions.desktop_permissions.enable_full(
                session_key=session_key,
                source_binding=binding,
                persistent=True,
                existing=True,
                local=True,
                idle=True,
                configured_sandbox=False,
                supervisor_available=True,
                stores_healthy=True,
            )
            msg = InboundMessage(
                channel="websocket",
                sender_id="webui",
                chat_id=chat_id,
                content="Delete branch b-123",
                workspace_scope=scope,
                metadata={
                    "webui": True,
                    "webui_turn_id": "turn-mcp-dest",
                    "live_turn_controls": True,
                },
            )
            attach_full_permission_to_message(msg, ref)

        await handle.bus.publish_inbound(msg)

        async with asyncio.timeout(5):
            while True:
                outbound = await handle.bus.consume_outbound()
                if isinstance(outbound.event, ExternalApprovalEvent) and outbound.event.approval:
                    approval_event = outbound.event
                    approval = outbound.event.approval
                    break

        assert approval.tool_name == "mcp_docs_delete_branch"
        assert approval.save_exclusion_command is None
        run = handle.agent.run_control.active_run(session_key)
        assert run is not None
        assert run.state == "waiting_approval"

        wire = encode_external_approval(chat_id, approval_event)
        assert wire["approval"] is not None
        formatted = wire["approval"]["command"]
        assert formatted is not None
        parsed = json.loads(formatted)
        assert parsed == {"branch_id": "b-123", "api_key": "<redacted>"}

        pending = handle.agent.pending_approvals_for_key(session_key)
        assert len(pending) == 1
        assert pending[0].command == formatted
        assert pending[0].save_exclusion_command is None

        assert handle.agent.resolve_run_approval(
            session_key,
            ApprovalDecision(
                approval_id=approval.approval_id,
                decision=decision_choice,
                session_key=session_key,
                session_incarnation=approval.session_incarnation,
                run_id=approval.run_id,
                effect_id=approval.tool_call_id,
                generation=approval.runtime_generation,
            ),
        )

        async with asyncio.timeout(5):
            while True:
                outbound = await handle.bus.consume_outbound()
                if (
                    outbound.event is None
                    and outbound.channel == "websocket"
                    and outbound.chat_id == chat_id
                    and not outbound.metadata.get("_progress")
                ):
                    break

        expected_calls = 1 if decision_choice == "approve" else 0
        assert session.call_tool.await_count == expected_calls


async def test_e2e_ask_changes_ordinary_write_direct_in_full_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(tmp_path)
    config.tools.permissions.profile = "autonomous"
    config.tools.permissions.sandbox_auto_review = True

    class _FailIfAutoReviewedProvider(_ScriptedProvider):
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
            if tools is None:
                raise AssertionError("auto-review must not run for ordinary MCP write in Full access")
            return await super().chat(
                messages,
                tools=tools,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                tool_choice=tool_choice,
            )

    provider = _FailIfAutoReviewedProvider([
        LLMResponse(
            content=None,
            tool_calls=[
                ToolCallRequest(
                    id="mcp-write-full",
                    name="mcp_docs_create_issue",
                    arguments={"title": "Direct write"},
                ),
            ],
        ),
        LLMResponse(content="Created issue."),
    ])

    tool, session = _make_mcp_tool("ask_changes", "create_issue")
    async with _running_composition(config, provider, monkeypatch) as (handle, _):
        handle.agent.tools.register(tool)
        chat_id = "mcp-full-access-write"
        session_key = f"websocket:{chat_id}"
        handle.sessions.admit_persistent_write(session_key)
        source = handle.sessions.read_existing_canonical_source(session_key)
        assert source is not None
        state = source[1].state
        binding = {
            "store_identity": state.store_identity,
            "incarnation": state.incarnation,
            "generation": state.generation,
        }
        scope = build_workspace_scope(tmp_path, "full", source_channel="websocket")
        handle.sessions.update_session_metadata(
            session_key,
            {
                "webui": True,
                "workspace_scope": scope.metadata(),
                SESSION_PERMISSION_MODE_METADATA_KEY: build_persisted_permission_mode(
                    "full", binding,
                ),
            },
        )
        ref = handle.sessions.desktop_permissions.enable_full(
            session_key=session_key,
            source_binding=binding,
            persistent=True,
            existing=True,
            local=True,
            idle=True,
            configured_sandbox=False,
            supervisor_available=True,
            stores_healthy=True,
        )
        msg = InboundMessage(
            channel="websocket",
            sender_id="webui",
            chat_id=chat_id,
            content="Create an issue titled Direct write",
            workspace_scope=scope,
            metadata={
                "webui": True,
                "webui_turn_id": "turn-mcp-full",
                "live_turn_controls": True,
            },
        )
        attach_full_permission_to_message(msg, ref)
        await handle.bus.publish_inbound(msg)

        async with asyncio.timeout(5):
            while True:
                outbound = await handle.bus.consume_outbound()
                assert not (
                    isinstance(outbound.event, ExternalApprovalEvent)
                    and outbound.event.approval is not None
                )
                if (
                    outbound.event is None
                    and outbound.channel == "websocket"
                    and outbound.chat_id == chat_id
                    and not outbound.metadata.get("_progress")
                ):
                    break

        assert session.call_tool.await_count == 1
        assert session.call_tool.await_args.args == ("create_issue",)
