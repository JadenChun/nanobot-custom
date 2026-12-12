"""Subset of the pinned cua-driver 0.68.0 SDK used by kohaku.computer_use.cua_adapter."""

from enum import Enum
from pathlib import Path
from typing import ClassVar

__version__: str

def get_binary_path() -> Path: ...

class SessionPermissionMode(Enum):
    STANDARD = 0
    BOUNDED = 1
    UNRESTRICTED = 2

class CaptureScope(Enum):
    AUTO = 0
    WINDOW = 1
    DESKTOP = 2

class ActionEffect(Enum):
    CONFIRMED = 0
    PARTIAL = 1
    UNVERIFIABLE = 2
    SUSPECTED_NOOP = 3
    REFUSED = 4

class ActionRoute(Enum):
    ACCESSIBILITY = 0
    SYNTHETIC_EVENTS = 1
    GLOBAL_INPUT = 2
    SYSTEM_API = 3
    DOM = 4
    TRUSTED_INPUT = 5

class ActionEscalationTarget(Enum):
    PIXEL = 0
    FOREGROUND = 1

class ActionEscalationReason(Enum):
    ROUTE_UNAVAILABLE = 0
    DELIVERY_FAILED = 1
    EFFECT_UNCONFIRMED = 2
    SUSPECTED_NOOP = 3
    PERMISSION_REQUIRED = 4

class ActionCompletion(Enum):
    NOT_STARTED = 0
    COMPLETED = 1
    UNKNOWN = 2

class RuntimeAuthorizationOptions:
    def __init__(
        self,
        *,
        allowed_modes: list[SessionPermissionMode],
        compatibility_mode: SessionPermissionMode,
        compatibility_capability_manifest_path: str | None = ...,
        compatibility_bounded_manifest_path: str | None,
        unrestricted_acknowledged: bool,
        max_session_ttl_seconds: int,
        max_idle_ttl_seconds: int,
    ) -> None: ...

class ConfiguredDriverOptions:
    def __init__(
        self, *, claude_code_compatibility: bool, authorization: RuntimeAuthorizationOptions
    ) -> None: ...

class EmbeddedEnvironmentVariable:
    def __init__(self, *, name: str, value: str) -> None: ...

class PrivateWorkerOptions:
    def __init__(
        self,
        *,
        binary_path: str,
        host_bundle_id: str,
        startup_timeout_ms: int | None,
        shutdown_timeout_ms: int | None,
        configured_driver: ConfiguredDriverOptions,
        environment: list[EmbeddedEnvironmentVariable],
        inherit_stderr: bool,
    ) -> None: ...

class StartSessionInput:
    def __init__(
        self,
        *,
        session: str | None,
        capture_scope: CaptureScope | None,
        cursor_theme: None,
        cursor_motion: None,
        cursor_badge: None,
    ) -> None: ...

class StartSessionOutput: ...

class EndSessionInput:
    def __init__(self, *, session: str | None) -> None: ...

class EndSessionOutput:
    session: str
    active: bool

class SetAgentCursorEnabledInput:
    def __init__(self, *, session: str, enabled: bool) -> None: ...

class ListWindowsInput:
    def __init__(self, *, pid: int | None, on_screen_only: bool | None) -> None: ...

class WindowInfo:
    window_id: int
    pid: int | None
    app_name: str
    title: str
    is_on_screen: bool
    z_index: int | None
    layer: int | None

class ListWindowsOutput:
    windows: list[WindowInfo]

class ImageContent:
    mime_type: str
    data_base64: str

class ActionEscalation:
    target: ActionEscalationTarget
    reason: ActionEscalationReason

class _ActionError:
    code: str
    hint: str | None

class ActionResult:
    effect: ActionEffect
    route: ActionRoute
    escalation: ActionEscalation | None
    summary: str | None
    error: _ActionError | None
    hint: str | None

class ToolResult:
    text: str
    images: list[ImageContent]
    structured_json: str | None
    is_error: bool
    error_code: str | None
    action: ActionResult | None
    degraded: bool
    raw_json: str

class _ToolError(DriverError):
    tool: str
    message: str
    error_code: str

class _InvalidArguments(DriverError):
    tool: str
    reason: str

class _ActionInterrupted(DriverError):
    completion: ActionCompletion
    reason: str

class DriverError(Exception):
    Tool: ClassVar[type[_ToolError]]
    InvalidArguments: ClassVar[type[_InvalidArguments]]
    ActionInterrupted: ClassVar[type[_ActionInterrupted]]

class CuaDriver:
    @classmethod
    def create_private_worker(cls, options: PrivateWorkerOptions) -> CuaDriver: ...
    async def shutdown(self) -> None: ...
    async def call_tool(self, name: str, arguments_json: str) -> ToolResult: ...
    async def list_windows(self, input: ListWindowsInput) -> ListWindowsOutput: ...
    async def start_session(self, input: StartSessionInput) -> StartSessionOutput: ...
    async def end_session(self, input: EndSessionInput) -> EndSessionOutput: ...
    async def set_agent_cursor_enabled(self, input: SetAgentCursorEnabledInput) -> ToolResult: ...
