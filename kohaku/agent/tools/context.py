"""Runtime context for tool construction."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Protocol, cast, runtime_checkable

if TYPE_CHECKING:
    from kohaku.agent.delegation import ForegroundAgentManager
    from kohaku.agent.subagent import RetiredSubagentAuthority, SubagentManager
    from kohaku.agent.tools.exec_session import ExecSessionManager
    from kohaku.agent.tools.file_state import FileStates
    from kohaku.agent.tools.runtime_control import RuntimeControl
    from kohaku.agent.write_guard import FileLockRegistry
    from kohaku.bus.queue import MessageBus
    from kohaku.config.schema import ProviderConfig, ToolsConfig
    from kohaku.context_repo import ResourceAccessPolicy
    from kohaku.cron.service import CronService
    from kohaku.providers.factory import ProviderSnapshot
    from kohaku.security.workspace_access import WorkspaceSandboxStatus, WorkspaceScope
    from kohaku.session.manager import SessionManager
    from kohaku.session.source_store import SourceState
    from kohaku.session.workspace_focus import WorkspaceFocusOwner
    from kohaku.utils.llm_runtime import LLMRuntime

_CURRENT_REQUEST_CONTEXT: ContextVar["RequestContext | None"] = ContextVar(
    "nanobot_tool_request_context",
    default=None,
)


@dataclass(frozen=True, slots=True)
class ToolExecutionIdentity:
    """Trusted writer-minted identity for the currently executing tool call."""

    execution_id: str
    event_id: str
    ordinal: int
    run_id: str
    stream_id: str
    tool_call_id: str
    tool_name: str

    def __post_init__(self) -> None:
        for field_name in ("execution_id", "event_id", "run_id", "stream_id", "tool_name"):
            value: object = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if not isinstance(cast(object, self.tool_call_id), str):
            raise ValueError("tool_call_id must be a string")
        if type(cast(object, self.ordinal)) is not int or self.ordinal < 0:
            raise ValueError("ordinal must be a non-negative integer")


@dataclass(frozen=True)
class RequestContext:
    """Per-request context injected into tools at message-processing time."""
    channel: str
    chat_id: str
    message_id: str | None = None
    session_key: str | None = None
    original_user_text: str | None = None
    runtime: LLMRuntime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    sender_id: str | None = None
    turn_id: str | None = None
    workspace: Path | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    workspace_scope: WorkspaceScope | None = None
    persistent_session: bool = True
    managed_webui_origin: bool = False
    source_state: SourceState | None = None
    media_root: Path | None = None
    tool_execution: ToolExecutionIdentity | None = None
    # Shared across tool calls in this turn, never serialized or supplied by the model.
    listed_chats: dict[str, SourceState] = field(default_factory=dict, compare=False, repr=False)

    @property
    def tool_execution_id(self) -> str | None:
        return self.tool_execution.execution_id if self.tool_execution is not None else None

    @property
    def tool_call_id(self) -> str | None:
        return self.tool_execution.tool_call_id if self.tool_execution is not None else None

    @property
    def tool_event_id(self) -> str | None:
        return self.tool_execution.event_id if self.tool_execution is not None else None

    @property
    def tool_ordinal(self) -> int | None:
        return self.tool_execution.ordinal if self.tool_execution is not None else None

    @property
    def run_id(self) -> str | None:
        return self.tool_execution.run_id if self.tool_execution is not None else None

    @property
    def stream_id(self) -> str | None:
        return self.tool_execution.stream_id if self.tool_execution is not None else None


@runtime_checkable
class ContextAware(Protocol):
    def set_context(self, ctx: RequestContext) -> None:
        ...


def bind_request_context(ctx: RequestContext) -> Token[RequestContext | None]:
    return _CURRENT_REQUEST_CONTEXT.set(ctx)


def reset_request_context(token: Token[RequestContext | None]) -> None:
    _CURRENT_REQUEST_CONTEXT.reset(token)


@contextmanager
def request_context(ctx: RequestContext):
    """Bind one immutable request snapshot and restore the previous value."""
    token = bind_request_context(ctx)
    try:
        yield ctx
    finally:
        reset_request_context(token)


def current_request_context() -> RequestContext | None:
    return _CURRENT_REQUEST_CONTEXT.get()


def current_request_session_key() -> str | None:
    ctx = current_request_context()
    return ctx.session_key if ctx else None


def calling_session_key(context: object = None) -> str:
    """The Kohaku session making a tool call.

    A delegated child carries its own key; callers that need the root of a
    delegation tree map it themselves.
    """
    key = getattr(context, "session_key", None)
    if isinstance(key, str) and key:
        return key
    request = current_request_context()
    if request is not None:
        if request.session_key:
            return request.session_key
        if request.channel and request.chat_id:
            return f"{request.channel}:{request.chat_id}"
    return "kohaku-default"


@dataclass(frozen=True)
class ForkToolDependencies:
    """Trusted construction inputs supplied by the owning foreground harness."""

    foreground_manager: ForegroundAgentManager
    resource_policy: ResourceAccessPolicy
    file_locks: FileLockRegistry
    crawler_enabled: bool = False
    explore_max_iterations: int = 100


@dataclass
class ToolContext:
    config: ToolsConfig
    workspace: str
    bus: MessageBus | None = None
    subagent_manager: SubagentManager | RetiredSubagentAuthority | None = None
    cron_service: CronService | None = None
    exec_session_manager: ExecSessionManager | None = None
    sessions: SessionManager | None = None
    file_state_store: FileStates | None = None
    provider_snapshot_loader: Callable[..., ProviderSnapshot] | None = None
    image_generation_provider_configs: dict[str, ProviderConfig] | None = None
    media_root: Path | None = None
    timezone: str = "UTC"
    workspace_sandbox: WorkspaceSandboxStatus | None = None
    runtime_control: RuntimeControl | None = None
    fork_dependencies: ForkToolDependencies | None = None
    workspace_focus_owner: WorkspaceFocusOwner | None = None


@dataclass(frozen=True, slots=True)
class ExternalToolContext:
    """Data-only construction inputs exposed to installed tool plugins."""

    config: ToolsConfig
    workspace: str
    timezone: str
    workspace_sandbox: WorkspaceSandboxStatus | None = None
