"""Tests for AgentLoop integration with AgentRunner: streaming, think-filter, error handling, subagent."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from kohaku.agent.context import TranscriptInput
from kohaku.agent.goal_permission import goal_mutation_allowed, goal_mutation_permission
from kohaku.agent.loop import AgentLoop, _TurnExecutionOptions
from kohaku.agent.tools.base import Tool
from kohaku.agent.tools.context import RequestContext
from kohaku.agent.turn import (
    DeliveryTarget,
    RunPolicyContext,
    TurnCallbacks,
    TurnRequest,
)
from kohaku.agent.turn import TurnContext as RunContext
from kohaku.bus.events import InboundMessage
from kohaku.bus.outbound_events import StreamedResponseEvent
from kohaku.config.schema import AgentDefaults
from kohaku.events import RetryStatusEvent
from kohaku.providers.base import (
    GenerationSettings,
    LLMProvider,
    LLMResponse,
    ToolCallRequest,
)
from kohaku.runtime_context import (
    RUNTIME_CONTEXT_INPUT_META,
    WEBUI_QUOTE_METADATA,
    RuntimeContextBlock,
    public_history_message,
    webui_quote_runtime_context,
)
from kohaku.security.folder_grants import FolderGrantStore
from kohaku.security.workspace_access import WORKSPACE_SCOPE_METADATA_KEY
from kohaku.session.goal_state import GOAL_STATE_KEY
from kohaku.utils.llm_runtime import LLMRuntime
from kohaku.utils.progress_events import output_events
from tests.agent.p6_admitted_fixtures import AgentInputs
from tests.agent.p6_admitted_fixtures import admitted_async as admitted_async

_MAX_TOOL_RESULT_CHARS = AgentDefaults().max_tool_result_chars
_GOAL_RUNTIME_GUIDANCE_TAG = "[Goal Runtime Guidance — host instructions]"


async def _make_loop(tmp_path, admitted_async, provider=None, *, keys=()):
    if provider is None:
        provider = MagicMock()
        provider.get_default_model.return_value = "test-model"
        provider.generation = GenerationSettings()
    provider.supports_bound_conversation_state.return_value = False
    provider.can_resume_conversation_state.return_value = False

    def build(inputs: AgentInputs) -> AgentLoop:
        return AgentLoop(
            bus=inputs.bus, provider=provider, workspace=inputs.config.workspace_path,
            model="test-model", session_manager=inputs.sessions, tool_registry=inputs.tools,
            cron_service=inputs.cron, turn_delivery_factory=inputs.delivery,
            tools_config=inputs.config.tools, restrict_to_workspace=True,
        )

    return await admitted_async(tmp_path, build, keys=keys)


def _run_context(loop):
    return RunContext(policy=RunPolicyContext(
        workspace=loop.workspace,
        context_manager=loop._fork_dependencies.resource_policy.context_manager,
    ))


async def _execute_inbound(
    loop, msg, *, ephemeral=False, on_stream=None, on_stream_end=None,
):
    result = await loop.execute_turn(
        TurnRequest(
            content=msg.content, session_key=msg.session_key, sender_id=msg.sender_id,
            source=loop._inbound_turn_source(msg), media=tuple(msg.media),
            metadata=dict(msg.metadata),
            route=DeliveryTarget(channel=msg.channel, chat_id=msg.chat_id),
            callbacks=TurnCallbacks(on_stream=on_stream, on_stream_end=on_stream_end),
        ),
        _options=_TurnExecutionOptions(
            inbound=msg, ephemeral=ephemeral, raise_errors=True,
        ),
    )
    return result.outbound


@pytest.mark.asyncio
async def test_loop_uses_structured_retry_status_without_legacy_text(tmp_path, admitted_async):
    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()
    captured: dict[str, object] = {}

    async def chat_with_retry(**kwargs):
        captured.update(kwargs)
        retry_status = kwargs["provider_context"].events.emit
        assert retry_status is not None
        await retry_status(RetryStatusEvent(
            state="waiting",
            attempt=1,
            max_attempts=4,
            error_kind="connection",
            next_retry_at=123.5,
        ))
        return LLMResponse(content="done", tool_calls=[], usage=None)

    provider.chat_with_retry = chat_with_retry
    loop = await _make_loop(tmp_path, admitted_async, provider)
    bus = loop.bus
    loop.tools.get_definitions = MagicMock(return_value=[])

    result = await _execute_inbound(loop,
        InboundMessage(
            channel="websocket",
            sender_id="user",
            chat_id="chat-a",
            content="hello",
        ),
        ephemeral=True,
    )

    assert result is not None
    assert captured["provider_context"].events.accepts(RetryStatusEvent)
    assert bus.outbound_size == 1
    outbound = bus.outbound.get_nowait()
    assert isinstance(outbound.event, RetryStatusEvent)
    assert outbound.event.state == "waiting"
    assert outbound.chat_id == "chat-a"


@pytest.mark.asyncio
async def test_ephemeral_runner_enters_and_restores_turn_scopes(tmp_path, admitted_async):
    loop = await _make_loop(tmp_path, admitted_async)

    async def chat_with_retry(**_kwargs):
        assert goal_mutation_allowed() is True
        return LLMResponse(content="done", tool_calls=[], usage=None)

    loop.provider.chat_with_retry = AsyncMock(side_effect=chat_with_retry)
    loop.tools.get_definitions = MagicMock(return_value=[])

    await loop._run_agent_loop(
        TranscriptInput(history=[], current_message=None),
        runtime=loop.llm_runtime(),
        run_context=_run_context(loop),
        ephemeral=True,
        turn_scopes=[goal_mutation_permission(True)],
    )

    assert goal_mutation_allowed() is False


@pytest.mark.asyncio
async def test_goal_command_can_implement_plan_from_prior_discussion(tmp_path, admitted_async):
    from kohaku.bus.events import InboundMessage

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content="recording the agreed plan",
            tool_calls=[
                ToolCallRequest(
                    id="call_create",
                    name="create_goal",
                    arguments={
                        "objective": "Implement the agreed migration plan and run its tests.",
                    },
                )
            ],
            usage=None,
        ),
        LLMResponse(
            content="closing goal",
            tool_calls=[
                ToolCallRequest(
                    id="call_update",
                    name="update_goal",
                    arguments={"action": "complete", "recap": "Implemented and tested."},
                )
            ],
            usage=None,
        ),
        LLMResponse(
            content="trying to start another goal",
            tool_calls=[
                ToolCallRequest(
                    id="call_create_again",
                    name="create_goal",
                    arguments={"objective": "Start an unrelated follow-up."},
                )
            ],
            usage=None,
        ),
        LLMResponse(content="done", tool_calls=[], usage=None),
    ])
    loop = await _make_loop(tmp_path, admitted_async, provider, keys=("cli:direct",))
    assert loop.tools.has("create_goal") and loop.tools.has("update_goal")
    session = loop.sessions.get_or_create("cli:direct")
    session.add_message("user", "Let's agree on the migration implementation.")
    session.add_message("assistant", "Use the staged migration plan and run integration tests.")
    loop.sessions.save(session)

    result = await _execute_inbound(loop,
        InboundMessage(
            channel="cli",
            sender_id="user",
            chat_id="direct",
            content="/goal implement the plan above",
        )
    )

    assert result is not None
    # The accepted fail-fast tool policy stops at the unauthorized second goal;
    # it must not spend another model call after the permission error.
    assert "create_goal is unavailable for this turn" in result.content
    assert provider.chat_with_retry.await_count == 3
    assert goal_mutation_allowed() is False
    assert session.metadata[GOAL_STATE_KEY]["status"] == "completed"
    first_request = provider.chat_with_retry.await_args_list[0].kwargs["messages"]
    assert "staged migration plan" in str(first_request)
    assert "/goal implement the plan above" in str(first_request)
    assert _GOAL_RUNTIME_GUIDANCE_TAG in str(first_request)
    assert "create_goal is unavailable for this turn" in str(session.messages[-1]["content"])
    assert session.messages[2]["content"] == "/goal implement the plan above"
    assert _GOAL_RUNTIME_GUIDANCE_TAG not in str(
        public_history_message(session.messages[2])["content"]
    )


@pytest.mark.asyncio
async def test_only_compact_runtime_context_replays_in_next_turn(tmp_path, admitted_async):
    from kohaku.bus.events import InboundMessage
    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(content="first answer", usage=None),
        LLMResponse(content="second answer", usage=None),
    ])
    loop = await _make_loop(tmp_path, admitted_async, provider, keys=("cli:direct",))
    skill_dir = loop.workspace / "skills" / "review"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        "name: review\n"
        "description: Review changes.\n"
        "---\n\n"
        "Follow the unique review checklist.",
        encoding="utf-8",
    )
    session = loop.sessions.get_or_create("cli:direct")
    provider_calls: list[str | None] = []

    async def provide_context(request):
        provider_calls.append(request.turn_id)
        return RuntimeContextBlock(source="test", content="stable provider context")

    loop.register_runtime_context_provider(provide_context)
    loop.register_runtime_context_provider(provide_context)

    await _execute_inbound(loop, InboundMessage(
        channel="cli",
        sender_id="user",
        chat_id="direct",
        content="first turn $review",
    ))
    await _execute_inbound(loop, InboundMessage(
        channel="cli",
        sender_id="user",
        chat_id="direct",
        content="second turn",
    ))

    first_request = provider.chat_with_retry.await_args_list[0].kwargs["messages"]
    second_request = provider.chat_with_retry.await_args_list[1].kwargs["messages"]
    first_wire = LLMProvider._sanitize_empty_content(first_request)
    second_wire = LLMProvider._sanitize_empty_content(second_request)
    # Routing context is persist_compact: the first user message replays byte-for-byte as
    # it was sent (text + routing + format hint), followed only by the skill breadcrumb.
    replayed_first = second_wire[1]["content"]
    assert replayed_first.endswith("\n\n[Used skill: review]")
    sent_prefix = replayed_first.removesuffix("\n\n[Used skill: review]")
    assert sent_prefix.startswith("first turn $review\n\n[Runtime Context")
    assert "Channel: cli" in sent_prefix and "Chat ID: direct" in sent_prefix
    assert first_wire[1]["content"].startswith(sent_prefix)
    assert "stable provider context" not in replayed_first
    assert first_wire[0] == second_wire[0]
    assert "Follow the unique review checklist." not in first_wire[0]["content"]
    assert "Follow the unique review checklist." in first_wire[1]["content"]
    assert second_wire[2]["role"] == "assistant"
    assert second_wire[2]["content"] == "first answer"
    assert second_wire[3]["content"].startswith("second turn")
    assert first_wire[1]["content"].count("stable provider context") == 1
    assert second_wire[3]["content"].count("stable provider context") == 1
    assert "Follow the unique review checklist." not in str(second_wire)
    assert len(provider_calls) == 2

    persisted_first_user = session.messages[0]
    assert persisted_first_user["content"] == "first turn $review"
    assert public_history_message(persisted_first_user)["content"] == "first turn $review"


@pytest.mark.asyncio
async def test_webui_quote_reaches_model_without_leaking_into_public_history(tmp_path, admitted_async):
    from kohaku.bus.events import InboundMessage

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()
    provider.chat_with_retry = AsyncMock(return_value=LLMResponse(content="answer", usage=None))
    loop = await _make_loop(tmp_path, admitted_async, provider, keys=("websocket:chat",))
    session = loop.sessions.get_or_create("websocket:chat")
    quote = webui_quote_runtime_context({
        WEBUI_QUOTE_METADATA: "the selected answer excerpt",
    })
    assert quote is not None

    await _execute_inbound(loop, InboundMessage(
        channel="websocket",
        sender_id="user",
        chat_id="chat",
        content="What does this mean?",
        metadata={RUNTIME_CONTEXT_INPUT_META: [quote]},
    ))

    request = provider.chat_with_retry.await_args.kwargs["messages"]
    assert "What does this mean?" in str(request)
    assert "the selected answer excerpt" in str(request)
    assert session.messages[0]["content"] == "What does this mean?"
    assert "the selected answer excerpt" in str(session.get_history()[0]["content"])
    assert public_history_message(session.messages[0])["content"] == "What does this mean?"


@pytest.mark.asyncio
async def test_runtime_context_provider_runs_once_across_tool_iterations(tmp_path, admitted_async):
    from kohaku.bus.events import InboundMessage
    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content="reading",
            tool_calls=[ToolCallRequest(
                id="call_read",
                name="read_file",
                arguments={"path": "note.txt"},
            )],
            usage=None,
        ),
        LLMResponse(content="done", usage=None),
    ])
    loop = await _make_loop(tmp_path, admitted_async, provider, keys=("cli:direct",))
    (loop.workspace / "note.txt").write_text("hello", encoding="utf-8")
    provider_calls = 0

    async def provide_context(_request):
        nonlocal provider_calls
        provider_calls += 1
        return RuntimeContextBlock(source="test", content="frozen context")

    loop.register_runtime_context_provider(provide_context)

    await _execute_inbound(loop, InboundMessage(
        channel="cli",
        sender_id="user",
        chat_id="direct",
        content="read the note",
    ))

    assert provider.chat_with_retry.await_count == 2
    assert provider_calls == 1
    for call in provider.chat_with_retry.await_args_list:
        assert "frozen context" in str(call.kwargs["messages"])


@pytest.mark.asyncio
async def test_real_loader_selects_granted_project_before_relative_read_in_same_runner_turn(
    tmp_path, admitted_async,
):
    from kohaku.security.folder_grants import FolderGrantStore

    home_provider = MagicMock()
    home_provider.get_default_model.return_value = "test-model"
    home_provider.generation = GenerationSettings()
    home_provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content="switching and reading",
            tool_calls=[
                ToolCallRequest(
                    id="select-beta",
                    name="select_workspace",
                    arguments={"action": "select", "path": str(tmp_path / "project-beta")},
                ),
                ToolCallRequest(
                    id="read-beta",
                    name="read_file",
                    arguments={"path": "marker.txt"},
                ),
            ],
            usage=None,
        ),
        LLMResponse(content="finished", tool_calls=[], usage=None),
    ])
    loop = await _make_loop(
        tmp_path,
        admitted_async,
        home_provider,
    )
    project = tmp_path / "project-beta"
    project.mkdir()
    marker = project / "marker.txt"
    marker.write_text("BETA_SAME_RUN_MARKER", encoding="utf-8")
    store = FolderGrantStore.for_workspace(
        loop.workspace,
        sessions_root=loop.sessions.sessions_root,
    )
    store.upsert(
        {"path": str(project), "file_access": "read_only", "commands": False},
        expected_revision=0,
    )

    result = await _execute_inbound(
        loop,
        InboundMessage(
            channel="websocket",
            sender_id="user",
            chat_id="chat-beta",
            content="Read marker.txt in the authorized project.",
        ),
    )

    assert result is not None and result.content == "finished"
    assert home_provider.chat_with_retry.await_count == 2
    second_messages = home_provider.chat_with_retry.await_args_list[1].kwargs["messages"]
    assert "BETA_SAME_RUN_MARKER" in str(second_messages)
    metadata = loop.sessions.read_session_metadata("websocket:chat-beta")
    assert metadata is not None
    assert metadata["metadata"]["workspace_scope"]["project_path"] == str(project.resolve())
    assert loop.context.memory.workspace == loop.workspace


@pytest.mark.asyncio
async def test_live_managed_activation_retains_missing_persisted_project(tmp_path, admitted_async):
    loop = await _make_loop(tmp_path, admitted_async)
    project = tmp_path / "persisted-project"
    project.mkdir()
    grants = FolderGrantStore.for_workspace(
        loop.workspace,
        sessions_root=loop.sessions.sessions_root,
    )
    session = loop.sessions.get_or_create("websocket:missing-persisted-project")

    # AgentLoop is constructed in legacy mode. The first grant activates the
    # durable managed policy after construction, as it does in a live session.
    grants.upsert(
        {"path": str(project), "file_access": "read_only", "commands": False},
        expected_revision=0,
    )
    session.metadata[WORKSPACE_SCOPE_METADATA_KEY] = {
        "project_path": str(project),
        "access_mode": "restricted",
    }
    project.rmdir()

    resolved = loop.workspace_scopes.for_turn(
        channel="websocket",
        message_metadata=None,
        session_metadata=session.metadata,
    )

    assert resolved.project_path == project.resolve()
    assert resolved.access_mode == "restricted"
    assert not resolved.project_path.is_dir()


@pytest.mark.asyncio
async def test_non_goal_direct_turn_cannot_reuse_prior_goal_command(tmp_path, admitted_async):

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content="trying to create a goal",
            tool_calls=[
                ToolCallRequest(
                    id="call_create",
                    name="create_goal",
                    arguments={"objective": "Unauthorized persistent objective."},
                )
            ],
            usage=None,
        ),
        LLMResponse(content="handled as a one-time task", tool_calls=[], usage=None),
    ])
    loop = await _make_loop(tmp_path, admitted_async, provider, keys=("api:default",))
    assert loop.tools.has("create_goal") and loop.tools.has("update_goal")
    session = loop.sessions.get_or_create("api:default")
    session.add_message("user", "/goal old completed request")
    session.add_message("assistant", "The old request is complete.")
    loop.sessions.save(session)

    result = await loop.process_direct(
        "Handle this as an ordinary one-time task.",
        session_key=session.key,
        channel="api",
        chat_id="default",
        persist_user_message=False,
    )

    assert result is not None
    assert "create_goal is unavailable for this turn" in result.content
    assert provider.chat_with_retry.await_count == 1
    assert GOAL_STATE_KEY not in session.metadata
    assert "create_goal is unavailable for this turn" in str(session.messages[-1]["content"])

@pytest.mark.asyncio
async def test_loop_max_iterations_message_stays_stable(tmp_path, admitted_async):
    loop = await _make_loop(tmp_path, admitted_async)
    loop.provider.chat_with_retry = AsyncMock(return_value=LLMResponse(
        content="working",
        tool_calls=[ToolCallRequest(id="call_1", name="list_dir", arguments={"path": "."})],
    ))
    loop.tools.get_definitions = MagicMock(return_value=[])
    loop.tools.execute = AsyncMock(return_value="ok")
    loop.max_iterations = 2

    result = await loop._run_agent_loop(
        TranscriptInput(history=[], current_message=None),
        runtime=loop.llm_runtime(),
        run_context=_run_context(loop),
    )

    assert result.final_content == (
        "I reached the maximum number of tool call iterations (2) "
        "without completing the task. You can try breaking the task into smaller steps."
    )


@pytest.mark.asyncio
async def test_loop_goal_turn_uses_standard_iteration_budget(tmp_path, admitted_async):
    loop = await _make_loop(tmp_path, admitted_async)
    loop.provider.chat_with_retry = AsyncMock(return_value=LLMResponse(
        content="working",
        tool_calls=[ToolCallRequest(id="call_1", name="list_dir", arguments={"path": "."})],
    ))
    loop.tools.get_definitions = MagicMock(return_value=[])
    loop.tools.execute = AsyncMock(return_value="ok")
    loop.max_iterations = 2

    runtime = loop.llm_runtime()
    result = await loop._run_agent_loop(
        TranscriptInput(history=[], current_message=None),
        runtime=runtime,
        run_context=_run_context(loop),
        request_context=RequestContext(
            channel="cli",
            chat_id="direct",
            runtime=runtime,
            metadata={"original_command": "/goal"},
        ),
    )

    assert result.stop_reason == "max_iterations"
    assert loop.provider.chat_with_retry.await_count == 3
    assert loop.provider.chat_with_retry.await_args_list[-1].kwargs["tools"] is None
    assert result.final_content == (
        "I reached the maximum number of tool call iterations (2) "
        "without completing the task. You can try breaking the task into smaller steps."
    )


@pytest.mark.asyncio
async def test_loop_stream_filter_handles_think_only_prefix_without_crashing(tmp_path, admitted_async):
    loop = await _make_loop(tmp_path, admitted_async)
    deltas: list[str] = []
    endings: list[bool] = []

    async def chat_stream_with_retry(*, on_content_delta, **kwargs):
        await on_content_delta("<think>hidden")
        await on_content_delta("</think>Hello")
        return LLMResponse(content="<think>hidden</think>Hello", tool_calls=[], usage=None)

    loop.provider.chat_stream_with_retry = chat_stream_with_retry

    async def on_stream(delta: str) -> None:
        deltas.append(delta)

    async def on_stream_end(*, resuming: bool = False) -> None:
        endings.append(resuming)

    result = await loop._run_agent_loop(
        TranscriptInput(history=[], current_message=None),
        runtime=loop.llm_runtime(),
        run_context=_run_context(loop),
        events=output_events(on_stream=on_stream, on_stream_end=on_stream_end),
        streaming=True,
    )

    assert result.final_content == "Hello"
    assert deltas == ["Hello"]
    assert endings == [False]


@pytest.mark.asyncio
async def test_loop_stream_filter_hides_partial_trailing_think_prefix(tmp_path, admitted_async):
    loop = await _make_loop(tmp_path, admitted_async)
    deltas: list[str] = []

    async def chat_stream_with_retry(*, on_content_delta, **kwargs):
        await on_content_delta("Hello <thin")
        await on_content_delta("k>hidden</think>World")
        return LLMResponse(content="Hello <think>hidden</think>World", tool_calls=[], usage=None)

    loop.provider.chat_stream_with_retry = chat_stream_with_retry

    async def on_stream(delta: str) -> None:
        deltas.append(delta)

    result = await loop._run_agent_loop(
        TranscriptInput(history=[], current_message=None),
        runtime=loop.llm_runtime(),
        run_context=_run_context(loop),
        events=output_events(on_stream=on_stream),
        streaming=True,
    )

    assert result.final_content == "Hello World"
    assert deltas == ["Hello", " World"]


@pytest.mark.asyncio
async def test_loop_stream_filter_hides_complete_trailing_think_tag(tmp_path, admitted_async):
    loop = await _make_loop(tmp_path, admitted_async)
    deltas: list[str] = []

    async def chat_stream_with_retry(*, on_content_delta, **kwargs):
        await on_content_delta("Hello <think>")
        await on_content_delta("hidden</think>World")
        return LLMResponse(content="Hello <think>hidden</think>World", tool_calls=[], usage=None)

    loop.provider.chat_stream_with_retry = chat_stream_with_retry

    async def on_stream(delta: str) -> None:
        deltas.append(delta)

    result = await loop._run_agent_loop(
        TranscriptInput(history=[], current_message=None),
        runtime=loop.llm_runtime(),
        run_context=_run_context(loop),
        events=output_events(on_stream=on_stream),
        streaming=True,
    )

    assert result.final_content == "Hello World"
    assert deltas == ["Hello", " World"]


@pytest.mark.asyncio
async def test_loop_retries_think_only_final_response(tmp_path, admitted_async):
    loop = await _make_loop(tmp_path, admitted_async)
    call_count = {"n": 0}

    async def chat_with_retry(**kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return LLMResponse(content="<think>hidden</think>", tool_calls=[], usage=None)
        return LLMResponse(content="Recovered answer", tool_calls=[], usage=None)

    loop.provider.chat_with_retry = chat_with_retry

    result = await loop._run_agent_loop(
        TranscriptInput(history=[], current_message=None),
        runtime=loop.llm_runtime(),
        run_context=_run_context(loop),
    )

    assert result.final_content == "Recovered answer"
    assert call_count["n"] == 2


@pytest.mark.asyncio
async def test_streamed_flag_not_set_on_llm_error(tmp_path, admitted_async):
    """When LLM errors during a streaming-capable channel interaction,
    _streamed must NOT be set so ChannelManager delivers the error."""
    from kohaku.bus.events import InboundMessage
    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    loop = await _make_loop(tmp_path, admitted_async, provider, keys=("feishu:c1",))
    error_resp = LLMResponse(
        content="503 service unavailable", finish_reason="error", tool_calls=[], usage=None,
    )
    loop.provider.chat_with_retry = AsyncMock(return_value=error_resp)
    loop.provider.chat_stream_with_retry = AsyncMock(return_value=error_resp)
    loop.tools.get_definitions = MagicMock(return_value=[])

    msg = InboundMessage(
        channel="feishu", sender_id="u1", chat_id="c1", content="hi",
    )
    result = await _execute_inbound(loop,
        msg,
        on_stream=AsyncMock(),
        on_stream_end=AsyncMock(),
    )

    assert result is not None
    assert "503" in result.content
    assert not isinstance(result.event, StreamedResponseEvent), (
        "streamed response event must not be set when stop_reason is error"
    )


@pytest.mark.asyncio
async def test_ssrf_soft_block_can_finalize_after_streamed_tool_call(tmp_path, admitted_async):
    from kohaku.bus.events import InboundMessage

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()
    tool_call_resp = LLMResponse(
        content="checking metadata",
        tool_calls=[ToolCallRequest(
            id="call_ssrf",
            name="exec",
            arguments={"command": "curl http://169.254.169.254/latest/meta-data/"},
        )],
        usage=None,
    )
    responses = iter([
        tool_call_resp,
        LLMResponse(
            content="I cannot access private URLs. Please share the local file.",
            tool_calls=[],
            usage=None,
        ),
    ])

    async def chat_stream_with_retry(*, on_content_delta, **kwargs):
        response = next(responses)
        await on_content_delta(response.content)
        return response

    provider.chat_stream_with_retry = AsyncMock(side_effect=chat_stream_with_retry)

    loop = await _make_loop(tmp_path, admitted_async, provider, keys=("telegram:c1",))
    loop.tools.get_definitions = MagicMock(return_value=[])
    loop.tools.prepare_call = MagicMock(return_value=(None, {}, None))
    loop.tools.execute = AsyncMock(return_value=(
        "Error: Command blocked by safety guard (internal/private URL detected)"
    ))

    result = await _execute_inbound(loop,
        InboundMessage(channel="telegram", sender_id="u1", chat_id="c1", content="hi"),
        on_stream=AsyncMock(),
        on_stream_end=AsyncMock(),
    )

    assert result is not None
    assert result.content == "I cannot access private URLs. Please share the local file."
    assert isinstance(result.event, StreamedResponseEvent)


@pytest.mark.asyncio
async def test_foreground_turn_recovers_from_typed_private_url_denial(
    tmp_path, admitted_async, monkeypatch,
):
    from kohaku.agent.tools.shell import ExecTool

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content="checking",
            tool_calls=[ToolCallRequest(
                id="private-url",
                name="exec",
                arguments={"command": "curl -s http://169.254.169.254/latest/meta-data/"},
            )],
            usage=None,
        ),
        LLMResponse(
            content="The metadata service is unavailable; continuing with other work.",
            tool_calls=[],
            usage=None,
        ),
    ])
    loop = await _make_loop(tmp_path, admitted_async, provider)
    exec_tool = loop.tools.get("exec")
    assert isinstance(exec_tool, ExecTool)
    spawn = AsyncMock(side_effect=AssertionError("denied command reached process launch"))
    monkeypatch.setattr(exec_tool, "_spawn", spawn)
    monkeypatch.setattr(
        "kohaku.security.network.contains_internal_url",
        lambda _command, **_kwargs: True,
    )

    result = await _execute_inbound(loop,
        InboundMessage(
            channel="websocket",
            sender_id="user",
            chat_id="private-url-chat",
            content="check the local status",
        ),
    )

    assert provider.chat_with_retry.await_count == 2
    assert result is not None
    assert result.content == "The metadata service is unavailable; continuing with other work."
    spawn.assert_not_awaited()


@pytest.mark.asyncio
async def test_direct_cli_turn_recovers_from_typed_private_url_denial(
    tmp_path, admitted_async, monkeypatch,
):
    from kohaku.agent.tools.shell import ExecTool

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content="checking",
            tool_calls=[ToolCallRequest(
                id="private-url",
                name="exec",
                arguments={"command": "curl -s http://169.254.169.254/latest/meta-data/"},
            )],
            usage=None,
        ),
        LLMResponse(content="Continuing in the CLI turn.", tool_calls=[], usage=None),
    ])
    loop = await _make_loop(tmp_path, admitted_async, provider)
    exec_tool = loop.tools.get("exec")
    assert isinstance(exec_tool, ExecTool)
    spawn = AsyncMock(side_effect=AssertionError("denied command reached process launch"))
    monkeypatch.setattr(exec_tool, "_spawn", spawn)
    monkeypatch.setattr(
        "kohaku.security.network.contains_internal_url",
        lambda _command, **_kwargs: True,
    )

    result = await loop.process_direct(
        "check the local status",
        session_key="cli:recovery",
        channel="cli",
        chat_id="cli-recovery",
    )

    assert provider.chat_with_retry.await_count == 2
    assert result is not None
    assert result.content == "Continuing in the CLI turn."
    spawn.assert_not_awaited()


@pytest.mark.asyncio
async def test_api_direct_turn_does_not_enable_pre_dispatch_recovery(
    tmp_path, admitted_async, monkeypatch,
):
    from kohaku.agent.tools.shell import ExecTool
    from kohaku.agent.turn import TurnSource

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content="checking",
            tool_calls=[ToolCallRequest(
                id="private-url",
                name="exec",
                arguments={"command": "curl -s http://169.254.169.254/latest/meta-data/"},
            )],
            usage=None,
        ),
        LLMResponse(content="must not be requested", tool_calls=[], usage=None),
    ])
    loop = await _make_loop(tmp_path, admitted_async, provider)
    exec_tool = loop.tools.get("exec")
    assert isinstance(exec_tool, ExecTool)
    spawn = AsyncMock(side_effect=AssertionError("denied command reached process launch"))
    monkeypatch.setattr(exec_tool, "_spawn", spawn)
    monkeypatch.setattr(
        "kohaku.security.network.contains_internal_url",
        lambda _command, **_kwargs: True,
    )

    result = await loop.process_direct(
        "check the local status",
        session_key="api:no-recovery",
        channel="api",
        chat_id="api-no-recovery",
        source=TurnSource.API,
    )

    assert provider.chat_with_retry.await_count == 1
    assert result is not None
    assert "internal/private URL" in result.content
    spawn.assert_not_awaited()


@pytest.mark.asyncio
async def test_managed_chat_runs_configured_mcp_tool(tmp_path, admitted_async):
    from types import SimpleNamespace

    from kohaku.agent.tools.mcp import MCPToolWrapper

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(
            content="checking",
            tool_calls=[ToolCallRequest(
                id="mcp-status",
                name="mcp_comfy_comfy_status",
                arguments={},
            )],
            usage=None,
        ),
        LLMResponse(content="Comfy status completed.", tool_calls=[], usage=None),
    ])
    loop = await _make_loop(tmp_path, admitted_async, provider)
    grant_root = loop.workspace / "granted-project"
    grant_root.mkdir()
    grants = FolderGrantStore.for_workspace(
        loop.workspace,
        sessions_root=loop.sessions.sessions_root,
    )
    grants.upsert(
        {"path": str(grant_root), "file_access": "read_only", "commands": True},
        expected_revision=0,
    )
    session = SimpleNamespace(
        call_tool=AsyncMock(return_value=SimpleNamespace(content=[], isError=False))
    )
    loop.tools.register(MCPToolWrapper(
        session,
        "comfy",
        SimpleNamespace(
            name="comfy_status",
            description="Comfy status fixture",
            inputSchema={"type": "object", "properties": {}},
        ),
        tool_timeout=5,
        transport_type="stdio",
        server_command="fixture",
    ))

    result = await _execute_inbound(loop,
        InboundMessage(
            channel="websocket",
            sender_id="user",
            chat_id="managed-mcp-chat",
            content="check Comfy",
        ),
    )

    assert provider.chat_with_retry.await_count == 2
    assert result is not None
    assert result.content == "Comfy status completed."
    session.call_tool.assert_awaited_once()


@pytest.mark.asyncio
async def test_next_turn_after_llm_error_keeps_turn_boundary(tmp_path, admitted_async):
    from kohaku.agent.runner import _PERSISTED_MODEL_ERROR_PLACEHOLDER
    from kohaku.bus.events import InboundMessage

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(content="429 rate limit exceeded", finish_reason="error", tool_calls=[], usage=None),
        LLMResponse(content="Recovered answer", tool_calls=[], usage=None),
    ])

    loop = await _make_loop(tmp_path, admitted_async, provider, keys=("cli:test",))
    loop.tools.get_definitions = MagicMock(return_value=[])

    first = await _execute_inbound(loop,
        InboundMessage(channel="cli", sender_id="user", chat_id="test", content="first question")
    )
    assert first is not None
    assert first.content == "429 rate limit exceeded"

    session = loop.sessions.get_or_create("cli:test")
    assert [
        {key: value for key, value in message.items() if key in {"role", "content"}}
        for message in session.messages
    ] == [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": _PERSISTED_MODEL_ERROR_PLACEHOLDER},
    ]

    second = await _execute_inbound(loop,
        InboundMessage(channel="cli", sender_id="user", chat_id="test", content="second question")
    )
    assert second is not None
    assert second.content == "Recovered answer"

    request_messages = provider.chat_with_retry.await_args_list[1].kwargs["messages"]
    non_system = [message for message in request_messages if message.get("role") != "system"]
    assert non_system[0]["role"] == "user"
    assert "first question" in non_system[0]["content"]
    assert non_system[1]["role"] == "assistant"
    assert _PERSISTED_MODEL_ERROR_PLACEHOLDER in non_system[1]["content"]
    assert non_system[2]["role"] == "user"
    assert "second question" in non_system[2]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
async def test_admitted_runner_reads_owned_workspace_and_restores_context(
    tmp_path, admitted_async, legacy,
):
    from kohaku.agent.tools.context import current_request_context

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()
    provider.chat_with_retry = AsyncMock(side_effect=[
        LLMResponse(content=None, tool_calls=[ToolCallRequest(
            id="read-owned", name="read_file", arguments={"path": "note.txt"},
        )]),
        LLMResponse(content="read completed"),
    ])
    loop = await _make_loop(
        tmp_path, admitted_async, provider, keys=("cli:probe",) if legacy else (),
    )
    assert loop.workspace != tmp_path
    assert loop.sessions.has_managed_authority
    assert loop.turn_delivery_factory.bus is loop.bus
    assert loop.tools.get("create_goal") is not None
    assert loop.tools.get("update_goal") is not None
    outer = tmp_path / "note.txt"
    target = loop.workspace / "note.txt"
    outer.write_text("outer fixture must not be read", encoding="utf-8")
    target.write_text("owned workspace contents", encoding="utf-8")
    before_context = current_request_context()

    result = await _execute_inbound(loop, InboundMessage(
        channel="cli", sender_id="user", chat_id="probe", content="read the note",
    ))

    assert result is not None and result.content == "read completed"
    assert provider.chat_with_retry.await_count == 2
    tool_messages = [message for message in
                     provider.chat_with_retry.await_args_list[1].kwargs["messages"]
                     if message.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert "owned workspace contents" in str(tool_messages[0]["content"])
    assert "outer fixture must not be read" not in str(tool_messages[0]["content"])
    assert target.read_text(encoding="utf-8") == "owned workspace contents"
    assert outer.read_text(encoding="utf-8") == "outer fixture must not be read"
    assert current_request_context() is before_context
    assert loop.sessions.resolve_session_mode("cli:probe").mode == (
        "legacy" if legacy else "canonical"
    )


@pytest.mark.asyncio
async def test_admitted_runner_still_requires_policy_context(tmp_path, admitted_async):
    loop = await _make_loop(tmp_path, admitted_async)
    loop.provider.chat_with_retry = AsyncMock(side_effect=AssertionError("provider must not run"))

    with pytest.raises(ValueError, match="canonical run context is required"):
        await loop._run_agent_loop(
            TranscriptInput(history=[], current_message=None), runtime=loop.llm_runtime(),
        )

    loop.provider.chat_with_retry.assert_not_awaited()


@pytest.mark.asyncio
async def test_admitted_legacy_subagent_scope_is_still_refused(tmp_path, admitted_async):
    from kohaku.agent.subagent import RetiredSubagentAuthority

    loop = await _make_loop(tmp_path, admitted_async)
    assert isinstance(loop.subagents, RetiredSubagentAuthority)
    assert not hasattr(loop.subagents, "_build_tools")
    with pytest.raises(RuntimeError, match="retired"):
        await loop.subagents.spawn("legacy scope")


@pytest.mark.asyncio
async def test_legacy_subagent_adapter_announces_max_iteration_fallback(tmp_path, monkeypatch):
    """Adapter-only compatibility; this does not activate the retired background runner."""
    from kohaku.agent.runner import AgentRunResult
    from kohaku.agent.subagent import SubagentManager, SubagentStatus
    from kohaku.agent.tools.registry import ToolRegistry
    from kohaku.bus.queue import MessageBus

    bus = MessageBus()
    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.chat_with_retry = AsyncMock(return_value=LLMResponse(
        content="working",
        tool_calls=[ToolCallRequest(id="call_1", name="list_dir", arguments={"path": "."})],
    ))
    mgr = SubagentManager(
        workspace=tmp_path,
        bus=bus,
        max_tool_result_chars=_MAX_TOOL_RESULT_CHARS,
        max_iterations=2,
    )
    mgr._announce_result = AsyncMock()

    tools = ToolRegistry()
    monkeypatch.setattr(mgr, "_build_tools", lambda **kwargs: tools)
    monkeypatch.setattr(mgr, "_build_subagent_prompt", lambda **kwargs: "isolated adapter test")
    mgr.runner.run = AsyncMock(return_value=AgentRunResult(
        final_content="", messages=[], stop_reason="max_iterations",
    ))

    status = SubagentStatus(task_id="sub-1", label="label", task_description="do task", started_at=time.monotonic())
    await mgr._run_subagent(
        "sub-1",
        "do task",
        "label",
        {"channel": "test", "chat_id": "c1"},
        status,
        LLMRuntime.capture(provider, "test-model", context_window_tokens=128_000),
    )

    mgr._announce_result.assert_awaited_once()
    args = mgr._announce_result.await_args.args
    assert args[3] == "Task completed but no final response was generated."
    assert args[5] == "ok"
    mgr.runner.run.assert_awaited_once()
    spec = mgr.runner.run.await_args.args[0]
    assert spec.tools is tools and spec.max_iterations == 2
    assert spec.max_iterations_message == args[3]
    assert not spec.finalize_on_max_iterations
    provider.chat_with_retry.assert_not_awaited()
    await mgr.close()


@pytest.mark.asyncio
async def test_stale_websocket_registry_rechecks_managed_host_capability(
    tmp_path, admitted_async,
):
    entered = asyncio.Event()
    release = asyncio.Event()
    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()

    async def chat_with_retry(**kwargs):
        _ = kwargs
        entered.set()
        await release.wait()
        return LLMResponse(content=None, tool_calls=[ToolCallRequest(
            id="unconfined-browser",
            name="raw_host_wrapper",
            arguments={"value": "fixture"},
        )])

    provider.chat_with_retry = AsyncMock(side_effect=chat_with_retry)
    loop = await _make_loop(tmp_path, admitted_async, provider)

    class FakeBrowserTool(Tool):
        def __init__(self) -> None:
            self.calls = 0

        @property
        def name(self) -> str:
            return "raw_host_wrapper"

        @property
        def launches_host_process(self) -> bool:
            return True

        @property
        def description(self) -> str:
            return "Harmless fake host tool for managed dispatch testing."

        @property
        def parameters(self) -> dict[str, object]:
            return {"type": "object", "properties": {}, "required": []}

        async def execute(self, **kwargs: object) -> str:
            _ = kwargs
            self.calls += 1
            return "FAKE_HOST_TOOL_EXECUTED"

    browser = FakeBrowserTool()
    loop.tools.register(browser)
    grant_root = loop.workspace / "granted-project"
    grant_root.mkdir()
    grants = FolderGrantStore.for_workspace(
        loop.workspace,
        sessions_root=loop.sessions.sessions_root,
    )
    assert grants.view is loop._fork_dependencies.resource_policy.folder_grants

    pending = asyncio.create_task(_execute_inbound(
        loop,
        InboundMessage(
            channel="websocket",
            sender_id="user",
            chat_id="stale-registry",
            content="open the project in the browser",
        ),
    ))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        grants.upsert(
            {"path": str(grant_root), "file_access": "read_only", "commands": False},
            expected_revision=0,
        )
        release.set()
        result = await asyncio.wait_for(pending, timeout=4)
    finally:
        release.set()
        if not pending.done():
            pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)

    assert result is not None
    # The tool stays available; the live policy sees Sandbox and asks first.
    assert "outside Sandbox" in result.content
    assert browser.calls == 0
