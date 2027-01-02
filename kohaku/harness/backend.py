"""Typed turn, process, and approval contracts for external harnesses."""

from __future__ import annotations

import contextvars
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, TypeVar, runtime_checkable

from kohaku.agent.approvals import (
    PendingTurnApproval,
    TurnApprovalRegistry,
    TurnApprovalSaveError,
)
from kohaku.events import NO_EVENTS, EventSink
from kohaku.session.harness_binding import SessionHarnessBinding as SessionHarnessBinding

if TYPE_CHECKING:
    from kohaku.agent.auto_review import AutoReviewResult
    from kohaku.agent.hook import AgentHook
    from kohaku.harness.registry import ModelTransportMode
    from kohaku.llm_usage.context import LLMUsageSource
    from kohaku.runtime_context import RuntimeContextBlock
    from kohaku.session.turn_writer import (
        SourceToolExecutionIdentity,
        SourceToolIntentBinding,
        SourceTurnWriter,
    )
    from kohaku.utils.llm_runtime import LLMRuntime


PendingExternalApproval = PendingTurnApproval
ExternalApprovalRegistry = TurnApprovalRegistry
ExternalApprovalSaveError = TurnApprovalSaveError


HOME_DISPATCH_GUIDANCE = (
    "## Kohaku Home work sessions\n"
    "Handle quick questions and status checks in Home. "
    "For a new work session, use Kohaku manage_chats with action=start. "
    "Never substitute an internal subagent or do the assigned work in Home. "
    "First use lookup_project_work to identify the project. "
    "Include the matching project_id when applicable. Ask if the destination is ambiguous. "
    "Supply a title, the full message with all limits, and a summary of at most 160 characters. "
    "For an existing chat, use list_sessions this turn and pass its exact @handle to manage_chats with action=send. "
    "Respect approval requirements. Report pending approval, sending, queued delivery, failure, or uncertainty accurately. "
    "A proposal or sending=true does not confirm delivery. "
    "Only claim a start or delivery after a Kohaku receipt or status check confirms it. "
    "If dispatch is unavailable, report the blocker. "
    "Return control to the user after dispatch so Home stays available while the worker runs."
)


class LoopbackBridgeHandle(Protocol):
    @property
    def base_url(self) -> str: ...

    @property
    def auth_token(self) -> str: ...

    async def close(self) -> None: ...


BridgeFactory = Callable[["LLMRuntime", "LLMUsageSource | None"], Awaitable[LoopbackBridgeHandle]]


@dataclass(frozen=True, slots=True)
class ExternalToolPolicy:
    mode: Literal["sandbox", "full_access"] = "sandbox"
    # None admits the workspace. An empty tuple admits read-only tools.
    write_scope: tuple[Path, ...] | None = None
    sandbox_excluded_commands: tuple[str, ...] = ()
    sandbox_allow_local_binding: bool = True
    sandbox_allow_unix_sockets: tuple[str, ...] = ()
    sandbox_allowed_domains: tuple[str, ...] = ()
    exact_write_paths: frozenset[Path] = frozenset()
    allowed_tools: frozenset[str] | None = None
    sandbox_command_dirs: tuple[Path, ...] = ()
    # Decoupled from write_scope so read-only / Home turns can still invoke Kohaku tools.
    allow_bridged_tools: bool = True

    @property
    def sandboxed(self) -> bool:
        return self.mode == "sandbox"


@dataclass(frozen=True, slots=True)
class ExternalBridgedTool:
    name: str
    description: str
    parameters: dict[str, object]


_T = TypeVar("_T")


class BridgedToolCallHooks(Protocol):
    """Per-turn host bridge hooks owned by ``ExternalHarnessRunner``."""

    async def run_bridged_task(
        self,
        factory: Callable[[], Awaitable[_T]],
        *,
        context: contextvars.Context | None = None,
    ) -> _T: ...

    async def prepare_bridged_call(
        self,
        tool_name: str,
        arguments: dict[str, object],
    ) -> tuple[str | None, SourceToolExecutionIdentity | None, SourceToolIntentBinding | None]: ...

    def record_bridged_artifacts(
        self,
        call_id: str | None,
        tool_name: str,
        media_artifacts: tuple[dict[str, object], ...],
        session_artifacts: tuple[dict[str, object], ...],
    ) -> None: ...


def format_runtime_context_blocks(blocks: Sequence[RuntimeContextBlock]) -> str:
    """Render Kohaku runtime context blocks as one turn-local metadata preamble."""
    parts = [block.content.strip() for block in blocks if block.content and block.content.strip()]
    return "\n\n".join(parts)


@dataclass(frozen=True, slots=True)
class ExternalTurnRequest:
    session_key: str
    run_id: str
    binding: SessionHarnessBinding
    workspace: Path
    prompt: str
    runtime: LLMRuntime
    hook: AgentHook
    writer: SourceTurnWriter
    is_authorized: Callable[[], bool]
    policy: ExternalToolPolicy = field(default_factory=ExternalToolPolicy)
    usage_source: LLMUsageSource | None = None
    prior_external_session_id: str | None = None
    on_session_id: Callable[[str], bool | None] | None = None
    on_approval: Callable[[PendingExternalApproval], Awaitable[None]] | None = None
    events: EventSink = NO_EVENTS
    private_roots: tuple[Path, ...] = ()
    on_approval_closed: Callable[[str], Awaitable[None]] | None = None
    retain_process: bool = True
    max_turns: int | None = None
    # Extra budget slices after the harness reports max_turns. Each slice
    # resumes the same external session with a fresh max_turns budget while the
    # previous slice made tool progress.
    max_continuations: int = 0
    approval_session_key: str | None = None
    authorize_tool: Callable[[str, dict[str, object]], bool] | None = None
    drain_steer: Callable[[Callable[[], Awaitable[None]], bool], Awaitable[list[str]]] | None = None
    auto_review: Callable[[ExternalToolCall, str], Awaitable[AutoReviewResult]] | None = None
    bridged_tools: tuple[ExternalBridgedTool, ...] = ()
    execute_bridged_tool: Callable[[str, dict[str, object]], Awaitable[dict[str, object]]] | None = None
    persist_session_binding: bool = True
    image_paths: tuple[str, ...] = ()
    model_transport: ModelTransportMode = "kohaku_bridge"
    runtime_context: tuple[RuntimeContextBlock, ...] = ()
    on_bridged_hooks_ready: Callable[[BridgedToolCallHooks], None] | None = None


@dataclass(frozen=True, slots=True)
class ExternalTurnOutcome:
    binding: SessionHarnessBinding
    content: str
    # "exhausted" means the turn budget ran out after resumable work. It is not
    # a failure: the external session remains intact and can continue.
    status: Literal["completed", "failed", "cancelled", "exhausted"]
    error: str | None = None
    tools_used: tuple[str, ...] = ()
    file_edits: tuple[dict[str, object], ...] = ()
    commands: tuple[tuple[str, str], ...] = ()
    continuation_rounds: int = 0
    # Final handoff written after budget exhaustion: progress and remaining work.
    handoff: str | None = None


@dataclass(frozen=True, slots=True)
class ExternalSessionStarted:
    session_id: str


@dataclass(frozen=True, slots=True)
class ExternalText:
    text: str


@dataclass(frozen=True, slots=True)
class ExternalReasoning:
    # None closes the current live reasoning segment.
    text: str | None


@dataclass(frozen=True, slots=True)
class ExternalToolCall:
    id: str
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True, slots=True)
class ExternalToolIntent:
    call: ExternalToolCall


@dataclass(frozen=True, slots=True)
class ExternalToolResult:
    call_id: str
    content: object
    is_error: bool = False
    dispatched: bool = True
    file_edit: dict[str, object] | None = None
    media_artifacts: tuple[dict[str, object], ...] = ()
    session_artifacts: tuple[dict[str, object], ...] = ()
    # The process attempted a file mutation on an OS-enforced read-only mount.
    read_only_failure: bool = False


@dataclass(frozen=True, slots=True)
class ExternalTurnFinished:
    error: str | None = None
    cancelled: bool = False
    final_text: str | None = None
    # The harness stopped because its turn budget ran out, not because it failed.
    exhausted: bool = False


@dataclass(frozen=True, slots=True)
class ExternalToolBatchReady:
    """The SDK finished reporting the current model response."""


@dataclass(frozen=True, slots=True)
class ExternalSteerAvailable:
    """The active run has guidance in its mailbox."""


@dataclass(frozen=True, slots=True)
class ExternalQueryFinished:
    """One SDK response ended while another query remains active."""


ExternalEvent = (
    ExternalSessionStarted | ExternalText | ExternalReasoning | ExternalToolIntent
    | ExternalToolResult | ExternalTurnFinished | ExternalToolBatchReady
    | ExternalSteerAvailable | ExternalQueryFinished
)
ExternalApprovalAction = Literal["approve", "approve_and_save", "deny"]
RequestApproval = Callable[[ExternalToolCall, str, bool], Awaitable[ExternalApprovalAction]]


class ExternalHarnessProcess(Protocol):
    def run(
        self, request: ExternalTurnRequest, approve: RequestApproval
    ) -> AsyncGenerator[ExternalEvent, None]: ...

    async def close(self) -> None: ...


@runtime_checkable
class StreamingSteerProcess(Protocol):
    """External process that accepts user input while a query is active."""

    async def send_steer(self, prompt: str) -> bool: ...

    def notify_steer(self) -> None: ...


class SessionHarnessBackend(Protocol):
    async def start(
        self, request: ExternalTurnRequest, *, resume: str | None, fork_session: bool
    ) -> ExternalHarnessProcess: ...


class HarnessCapabilityError(RuntimeError):
    """The external harness is unavailable in this installation."""
