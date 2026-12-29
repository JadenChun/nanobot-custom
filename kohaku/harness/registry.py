"""Single registry, capability metadata, tool normalization, and turn router for external harnesses."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from kohaku.session.harness_binding import EXTERNAL_HARNESSES, SessionHarnessBinding

if TYPE_CHECKING:
    from kohaku.harness.backend import ExternalToolCall
    from kohaku.utils.llm_runtime import LLMRuntime

ModelTransportMode = Literal["kohaku_bridge", "harness_native_auth", "provider_coupled"]
_VALID_MODEL_TRANSPORTS: frozenset[str] = frozenset({
    "kohaku_bridge", "harness_native_auth", "provider_coupled",
})
KOHAKU_MCP_SERVER_NAME = "kohaku"
KOHAKU_MCP_TOOL_PREFIX = f"mcp__{KOHAKU_MCP_SERVER_NAME}__"

_DEFAULT_NATIVE_OVERLAP_TOOLS: frozenset[str] = frozenset({
    "read_file", "write_file", "edit_file", "list_dir", "find_files", "grep",
    "exec", "exec_session", "list_exec_sessions",
    "tool_search", "read_artifact", "artifact_handoff",
})


def _invert_tool_map(native_to_canonical: Mapping[str, str]) -> dict[str, tuple[str, ...]]:
    grouped: dict[str, list[str]] = {}
    for native, canonical in native_to_canonical.items():
        grouped.setdefault(canonical, []).append(native)
    return {canonical: tuple(natives) for canonical, natives in grouped.items()}


@dataclass(frozen=True, slots=True)
class HarnessAvailability:
    """Observed runtime availability for one external harness."""

    available: bool
    reason: str | None = None

    def to_capability_payload(self) -> dict[str, bool | str]:
        if self.available:
            return {"available": True}
        payload: dict[str, bool | str] = {"available": False}
        if self.reason:
            payload["reason"] = self.reason
        return payload


@dataclass(frozen=True, slots=True)
class HarnessSpec:
    """Declarative specification for one external execution harness."""

    id: str
    display_name: str
    availability_check: Callable[[], HarnessAvailability]
    supports_direct_session: bool
    supports_dynamic_routing: bool
    supports_delegation: bool
    supports_images: bool
    supports_streaming_steer: bool
    model_transports: frozenset[ModelTransportMode]
    native_to_canonical: Mapping[str, str]
    canonical_to_native: Mapping[str, tuple[str, ...]]
    path_read_tools: frozenset[str]
    non_path_read_tools: frozenset[str]
    search_tools: frozenset[str]
    edit_tools: Mapping[str, str]
    exec_tools: frozenset[str]
    path_arg_keys: Mapping[str, tuple[str, ...]]
    default_path_arg_keys: tuple[str, ...]
    command_arg_keys: tuple[str, ...]
    arg_key_map: tuple[tuple[str, str], ...]
    native_overlap_tools: frozenset[str] = _DEFAULT_NATIVE_OVERLAP_TOOLS

    def is_available(self) -> HarnessAvailability:
        return self.availability_check()

    @property
    def read_only_tools(self) -> frozenset[str]:
        return self.path_read_tools | self.non_path_read_tools

    def canonical_tool_name(
        self,
        raw_name: str,
        *,
        mcp_prefix: str = KOHAKU_MCP_TOOL_PREFIX,
    ) -> str:
        if raw_name.startswith(mcp_prefix):
            return raw_name.removeprefix(mcp_prefix)
        return self.native_to_canonical.get(raw_name, raw_name)

    def normalize_allowed_tools(
        self,
        allowed: frozenset[str] | None,
    ) -> frozenset[str] | None:
        """Accept both canonical Kohaku tool names and harness-native names."""
        if allowed is None:
            return None
        normalized: set[str] = set()
        for name in allowed:
            if name in self.native_to_canonical or name in self.non_path_read_tools:
                normalized.add(name)
            elif name in self.canonical_to_native:
                normalized.update(self.canonical_to_native[name])
            else:
                normalized.add(name)
        return frozenset(normalized)

    def allows_exec(self, allowed: frozenset[str] | None) -> bool:
        if allowed is None:
            return True
        if "exec" in allowed:
            return True
        return bool(allowed & self.exec_tools)

    def extract_path_arg(
        self,
        raw_name: str,
        arguments: Mapping[str, object],
        *,
        default_workspace: Path | None = None,
    ) -> tuple[str | None, object]:
        keys = self.path_arg_keys.get(raw_name, self.default_path_arg_keys)
        for key in keys:
            if key in arguments:
                return key, arguments.get(key)
        primary_key = keys[0] if keys else None
        if default_workspace is not None and raw_name in self.search_tools and primary_key is not None:
            return primary_key, str(default_workspace)
        return primary_key, None

    def extract_command_arg(self, arguments: Mapping[str, object]) -> str:
        for key in self.command_arg_keys:
            value = arguments.get(key)
            if isinstance(value, str):
                return value
        return ""


def _check_claude_sdk_availability() -> HarnessAvailability:
    from kohaku.harness.claude_sdk import claude_sdk_available

    if claude_sdk_available():
        return HarnessAvailability(True)
    return HarnessAvailability(False, "sdk_missing")


def _check_antigravity_acp_availability() -> HarnessAvailability:
    from kohaku.harness.antigravity_acp import antigravity_acp_available

    if antigravity_acp_available():
        return HarnessAvailability(True)
    return HarnessAvailability(False, "cli_missing")


_CLAUDE_NATIVE_TO_CANONICAL: dict[str, str] = {
    "Read": "read_file",
    "Write": "write_file",
    "Edit": "edit_file",
    "NotebookEdit": "edit_file",
    "Bash": "exec",
    "Glob": "find_files",
    "Grep": "grep",
}

_ANTIGRAVITY_NATIVE_TO_CANONICAL: dict[str, str] = {
    "view_file": "read_file",
    "read_file": "read_file",
    "write_to_file": "write_file",
    "write_file": "write_file",
    "replace_file_content": "edit_file",
    "multi_replace_file_content": "edit_file",
    "notebook_edit": "edit_file",
    "run_command": "exec",
    "find_by_name": "find_files",
    "grep_search": "grep",
    "list_dir": "list_dir",
}

_ALL_ARG_KEY_MAP: tuple[tuple[str, str], ...] = (
    ("file_path", "path"),
    ("notebook_path", "path"),
    ("TargetFile", "path"),
    ("AbsolutePath", "path"),
    ("Path", "path"),
    ("CommandLine", "command"),
    ("old_string", "old_text"),
    ("new_string", "new_text"),
)

CLAUDE_SDK_SPEC = HarnessSpec(
    id="claude_sdk",
    display_name="Claude Code",
    availability_check=_check_claude_sdk_availability,
    supports_direct_session=True,
    supports_dynamic_routing=True,
    supports_delegation=True,
    supports_images=True,
    supports_streaming_steer=True,
    model_transports=frozenset({"kohaku_bridge", "harness_native_auth"}),
    native_to_canonical=_CLAUDE_NATIVE_TO_CANONICAL,
    canonical_to_native=_invert_tool_map(_CLAUDE_NATIVE_TO_CANONICAL),
    path_read_tools=frozenset({"Read", "Glob", "Grep"}),
    non_path_read_tools=frozenset(),
    search_tools=frozenset({"Glob", "Grep"}),
    edit_tools={"Write": "write_file", "Edit": "edit_file", "NotebookEdit": "edit_file"},
    exec_tools=frozenset({"Bash"}),
    path_arg_keys={
        "Glob": ("path",),
        "Grep": ("path",),
        "NotebookEdit": ("notebook_path",),
    },
    default_path_arg_keys=("file_path", "path"),
    command_arg_keys=("command",),
    arg_key_map=(
        ("file_path", "path"),
        ("notebook_path", "path"),
        ("old_string", "old_text"),
        ("new_string", "new_text"),
    ),
)

ANTIGRAVITY_ACP_SPEC = HarnessSpec(
    id="antigravity_acp",
    display_name="Antigravity",
    availability_check=_check_antigravity_acp_availability,
    supports_direct_session=False,
    supports_dynamic_routing=True,
    supports_delegation=True,
    supports_images=True,
    supports_streaming_steer=False,
    model_transports=frozenset({"provider_coupled"}),
    native_to_canonical=_ANTIGRAVITY_NATIVE_TO_CANONICAL,
    canonical_to_native=_invert_tool_map(_ANTIGRAVITY_NATIVE_TO_CANONICAL),
    path_read_tools=frozenset({"view_file", "read_file", "find_by_name", "grep_search", "list_dir"}),
    non_path_read_tools=frozenset({"read_url_content", "search_web", "read_resource", "list_resources"}),
    search_tools=frozenset({"find_by_name", "grep_search", "list_dir"}),
    edit_tools={
        "write_to_file": "write_file",
        "write_file": "write_file",
        "replace_file_content": "edit_file",
        "multi_replace_file_content": "edit_file",
        "notebook_edit": "edit_file",
    },
    exec_tools=frozenset({"run_command"}),
    path_arg_keys={},
    default_path_arg_keys=("TargetFile", "Path", "path", "file_path", "AbsolutePath"),
    command_arg_keys=("CommandLine", "command"),
    arg_key_map=(
        ("TargetFile", "path"),
        ("AbsolutePath", "path"),
        ("Path", "path"),
        ("file_path", "path"),
        ("CommandLine", "command"),
    ),
)


class HarnessRegistry:
    """Lookup table of external execution harnesses registered with Kohaku."""

    def __init__(self, specs: tuple[HarnessSpec, ...] = ()) -> None:
        self._specs: dict[str, HarnessSpec] = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: HarnessSpec) -> None:
        self._specs[spec.id] = spec

    def get(self, harness_id: object) -> HarnessSpec | None:
        if not isinstance(harness_id, str):
            return None
        return self._specs.get(harness_id)

    def all(self) -> tuple[HarnessSpec, ...]:
        return tuple(self._specs.values())

    def ids(self) -> frozenset[str]:
        return frozenset(self._specs)

    def direct_session_ids(self) -> frozenset[str]:
        return frozenset(spec.id for spec in self._specs.values() if spec.supports_direct_session)

    def capabilities(self) -> dict[str, dict[str, bool | str]]:
        return {
            spec.id: spec.is_available().to_capability_payload()
            for spec in self._specs.values()
        }


DEFAULT_HARNESS_REGISTRY = HarnessRegistry((CLAUDE_SDK_SPEC, ANTIGRAVITY_ACP_SPEC))
_ALL_NATIVE_TO_CANONICAL: dict[str, str] = {}
for _spec in DEFAULT_HARNESS_REGISTRY.all():
    _ALL_NATIVE_TO_CANONICAL.update(_spec.native_to_canonical)
if DEFAULT_HARNESS_REGISTRY.ids() != EXTERNAL_HARNESSES:
    raise RuntimeError(
        "DEFAULT_HARNESS_REGISTRY does not match session.harness_binding.EXTERNAL_HARNESSES"
    )


def get_harness_spec(harness_id: object) -> HarnessSpec | None:
    return DEFAULT_HARNESS_REGISTRY.get(harness_id)


def all_harness_specs() -> tuple[HarnessSpec, ...]:
    return DEFAULT_HARNESS_REGISTRY.all()


def registered_external_harnesses() -> frozenset[str]:
    return DEFAULT_HARNESS_REGISTRY.ids()


def is_registered_external_harness(harness: object) -> bool:
    return DEFAULT_HARNESS_REGISTRY.get(harness) is not None


def direct_session_harnesses() -> frozenset[str]:
    return DEFAULT_HARNESS_REGISTRY.direct_session_ids()


def harness_capabilities() -> dict[str, dict[str, bool | str]]:
    return DEFAULT_HARNESS_REGISTRY.capabilities()


def child_harness_parameter() -> dict[str, object]:
    hints: list[str] = []
    enum_values: list[str] = ["native"]
    for spec in DEFAULT_HARNESS_REGISTRY.all():
        if not spec.supports_delegation:
            continue
        enum_values.append(spec.id)
        if spec.is_available().available:
            hints.append(f'"{spec.id}" for {spec.display_name}')
    guidance = (
        f' Use "native" (default) for Kohaku execution or {", ".join(hints)} as the child harness.'
        if hints else ""
    )
    return {
        "type": "string",
        "enum": enum_values,
        "default": "native",
        "description": "Execution harness for this role." + guidance,
    }


def normalize_external_tool_call(
    call: ExternalToolCall,
    harness: str | None = None,
) -> ExternalToolCall:
    from kohaku.harness.backend import ExternalToolCall as ExternalToolCallType

    spec = get_harness_spec(harness) if harness is not None else None
    key_map = spec.arg_key_map if spec is not None else _ALL_ARG_KEY_MAP
    arguments = dict(call.arguments)
    for old, new in key_map:
        if old in arguments and new not in arguments:
            arguments[new] = arguments.pop(old)
    if spec is not None:
        name = spec.canonical_tool_name(call.name)
    elif call.name.startswith(KOHAKU_MCP_TOOL_PREFIX):
        name = call.name.removeprefix(KOHAKU_MCP_TOOL_PREFIX)
    else:
        name = _ALL_NATIVE_TO_CANONICAL.get(call.name, call.name)
    return ExternalToolCallType(call.id, name, arguments)


@dataclass(frozen=True, slots=True)
class TurnExecutionPlan:
    """Resolved external harness execution plan for one turn."""

    harness: str
    transport_mode: ModelTransportMode
    resume_slot: str
    persist_session_binding: bool


def resolve_turn_execution(
    binding: SessionHarnessBinding | None,
    runtime: LLMRuntime,
) -> TurnExecutionPlan | None:
    """Route one turn from ``(session harness_binding, selected runtime.provider)``.

    Provider-bound external models (e.g. ``antigravity/*`` or future Claude
    subscription models) always route dynamically to their own external session
    slot without altering or blocking a session's persisted ``harness_binding``.
    """
    provider = runtime.provider
    provider_harness: object = getattr(provider, "external_harness", None)
    spec = get_harness_spec(provider_harness)
    if spec is not None and spec.supports_dynamic_routing:
        raw_transport: object = getattr(provider, "model_transport", None)
        if isinstance(raw_transport, str) and raw_transport in _VALID_MODEL_TRANSPORTS:
            transport = cast(ModelTransportMode, raw_transport)
        elif "provider_coupled" in spec.model_transports:
            transport = "provider_coupled"
        elif "harness_native_auth" in spec.model_transports:
            transport = "harness_native_auth"
        else:
            transport = "kohaku_bridge"
        if transport not in spec.model_transports:
            transport = (
                "provider_coupled"
                if "provider_coupled" in spec.model_transports
                else "harness_native_auth"
                if "harness_native_auth" in spec.model_transports
                else "kohaku_bridge"
            )
        slot = spec.id if transport == "provider_coupled" else f"{spec.id}:{transport}"
        return TurnExecutionPlan(
            harness=spec.id,
            transport_mode=transport,
            resume_slot=slot,
            persist_session_binding=False,
        )
    if binding is not None:
        bound_spec = get_harness_spec(binding.harness)
        if bound_spec is not None:
            return TurnExecutionPlan(
                harness=bound_spec.id,
                transport_mode="kohaku_bridge",
                resume_slot=f"{bound_spec.id}:kohaku_bridge",
                persist_session_binding=True,
            )
    return None
