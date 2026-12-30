"""Internal execution policy for the main agent harness."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable, Collection
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from kohaku.agent.launch_confinement import (
    LAUNCH_CONFINEMENT_UNPROVEN as _LAUNCH_CONFINEMENT_UNPROVEN,
)
from kohaku.agent.launch_confinement import (
    LaunchConfinementAttestation,
    LaunchConfinementAttestor,
    launch_confinement_covers,
    nested_launch_id,
    nested_launch_path,
    register_launch_confinement_attestor,
    resolve_launch_confinement_attestor,
    unregister_launch_confinement_attestor,
)
from kohaku.agent.permission_rules import (
    EXTERNAL_EXEC_PATTERNS,
    LOCAL_DESTRUCTIVE_EXEC_PATTERNS,
    READ_ONLY_HUMAN_INPUT_ACTIONS,
    RISKY_EXEC_PATTERNS,
    WriteTargetGuard,
    changed_line_count,
    extract_saveable_sandbox_command,
    is_agent_state_file,
    is_autonomous_managed_path,
    is_large_replacement,
    match_exec_risk_reason,
    match_explicit_rule,
    mcp_destructive_reason,
    sandbox_exec_risk_reason,
)
from kohaku.agent.tools.base import Tool, ToolDenialKind, ToolDenialResult
from kohaku.agent.tools.filesystem import EditCandidate, EditContentBinding, EditFileTool
from kohaku.agent.tools.mcp import MCPToolWrapper
from kohaku.agent.tools.shell import ExecTool
from kohaku.agent.turn import ToolOutcome, TurnContext
from kohaku.agent.turn_admission import EffectApprovalAuthority
from kohaku.context_repo import ContextRepoManager
from kohaku.providers.base import ToolCallRequest
from kohaku.security.workspace_access import current_full_access

if TYPE_CHECKING:
    from kohaku.agent.tools.registry import ToolRegistry
    from kohaku.config.schema import PermissionProfile, ToolPermissionsConfig

__all__ = [
    "CompositeToolPolicy",
    "DelegatedReadOnlyPolicy",
    "LaunchConfinementAttestation",
    "LaunchConfinementAttestor",
    "RiskyActionPolicy",
    "ToolPolicy",
    "ToolPolicyDecision",
    "nested_launch_id",
    "nested_launch_path",
    "register_launch_confinement_attestor",
    "resolve_launch_confinement_attestor",
    "unregister_launch_confinement_attestor",
]

_APPROVAL_REQUIRED = "approval_required"
_POLICY_BLOCKED = "policy_blocked"
# Fallback when the policy is evaluated without a bound registry. Bound tools
# declare this themselves through ``Tool.launches_host_process``.
_HOST_PROCESS_TOOL_NAMES = frozenset({"agent_browser", "agent_device", "human_input", "run_cli_app"})


@dataclass(slots=True)
class ToolPolicyDecision:
    """Decision returned before executing a tool batch."""

    action: str = "allow"
    stop_reason: str | None = None
    response: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # ``True`` is reserved for the main agent's exact-effect approval flow. A
    # delegated read-only policy explicitly returns ``False`` so the caller
    # cannot accidentally create a pending approval or ask the user to elevate
    # an immutable role.
    requires_approval: bool = False
    # A concrete tool's validation result, not a consent decision.
    preflight_result: str | ToolOutcome | None = None
    edit_binding: EditContentBinding | None = None
    exec_cwd: Path | None = None
    exec_unsandboxed: bool = False
    exec_private_network: bool = False
    mcp_authorized: bool = False
    mcp_requires_fresh_generation: bool = False


class ToolPolicy:
    """Base policy surface for tool-batch interception."""

    def for_tools(self, tools: ToolRegistry) -> ToolPolicy:
        """Bind assessment to the registrations used by this response."""
        return self

    async def evaluate(
        self,
        *,
        messages: list[dict[str, Any]],
        tool_calls: list[ToolCallRequest],
    ) -> ToolPolicyDecision:
        return ToolPolicyDecision()

    def authorize_dispatch(
        self,
        tool_call: ToolCallRequest,
        arguments: dict[str, Any],
        turn_context: TurnContext | None,
    ) -> ToolPolicyDecision:
        return ToolPolicyDecision()

    def validate_write_target_binding(
        self,
        tool_call: ToolCallRequest,
        tool: Tool | None,
        params: object,
    ) -> tuple[str | ToolOutcome | None, Path | None]:
        return None, None

    def blocked_approval_calls(self) -> list[tuple[ToolCallRequest, ToolPolicyDecision]]:
        """Return prepared calls and decisions requiring approval from the last evaluate()."""
        return []


@dataclass(slots=True)
class CompositeToolPolicy(ToolPolicy):
    """Apply trusted child role policy before canonical risky-action policy."""

    policies: tuple[ToolPolicy, ...]

    def for_tools(self, tools: ToolRegistry) -> ToolPolicy:
        return CompositeToolPolicy(tuple(policy.for_tools(tools) for policy in self.policies))

    async def evaluate(
        self,
        *,
        messages: list[dict[str, Any]],
        tool_calls: list[ToolCallRequest],
    ) -> ToolPolicyDecision:
        for policy in self.policies:
            decision = await policy.evaluate(messages=messages, tool_calls=tool_calls)
            if decision.action != "allow":
                return decision
        return ToolPolicyDecision()

    def authorize_dispatch(
        self,
        tool_call: ToolCallRequest,
        arguments: dict[str, Any],
        turn_context: TurnContext | None,
    ) -> ToolPolicyDecision:
        edit_binding = None
        exec_cwd = None
        exec_unsandboxed = False
        exec_private_network = False
        mcp_authorized = False
        mcp_requires_fresh_generation = False
        for policy in self.policies:
            decision = policy.authorize_dispatch(tool_call, arguments, turn_context)
            if decision.action != "allow" or decision.preflight_result is not None:
                return decision
            if decision.edit_binding is not None:
                edit_binding = decision.edit_binding
            if decision.exec_cwd is not None:
                exec_cwd = decision.exec_cwd
                exec_unsandboxed = decision.exec_unsandboxed
                exec_private_network = decision.exec_private_network
            if decision.mcp_authorized:
                mcp_authorized = True
            if decision.mcp_requires_fresh_generation:
                mcp_requires_fresh_generation = True
        return ToolPolicyDecision(
            edit_binding=edit_binding,
            exec_cwd=exec_cwd,
            exec_unsandboxed=exec_unsandboxed,
            exec_private_network=exec_private_network,
            mcp_authorized=mcp_authorized,
            mcp_requires_fresh_generation=mcp_requires_fresh_generation,
        )

    def validate_write_target_binding(
        self, tool_call: ToolCallRequest, tool: Tool | None, params: object,
    ) -> tuple[str | ToolOutcome | None, Path | None]:
        target = None
        for policy in self.policies:
            error, assessed = policy.validate_write_target_binding(tool_call, tool, params)
            if error is not None:
                return error, None
            if assessed is not None:
                target = assessed
        return None, target

    def blocked_approval_calls(self) -> list[tuple[ToolCallRequest, ToolPolicyDecision]]:
        calls: list[tuple[ToolCallRequest, ToolPolicyDecision]] = []
        for policy in self.policies:
            calls.extend(policy.blocked_approval_calls())
        return calls


@dataclass(slots=True)
class DelegatedReadOnlyPolicy(ToolPolicy):
    """Non-elevatable policy used by planner/reviewer/explorer/crawler roles.

    Role registries are the first boundary, but a model can still emit a
    forged or stale tool call.  This policy validates the complete batch before
    execution.  Any disallowed, unknown, malformed, or state-changing call
    blocks the entire batch; ``approval_granted`` is intentionally ignored so a
    main-agent approval cannot turn a read-only delegate into a writer.
    """

    allowed_tools: Collection[str] = field(
        default_factory=cast("Callable[[], frozenset[str]]", frozenset),
    )
    role: str = "read_only"
    # Accepted for construction compatibility with generic policy factories.
    # It must not affect evaluation.
    approval_granted: bool = False

    _NEVER_READ_ONLY = frozenset({
        "write_file",
        "edit_file",
        "exec",
        "cron",
        "message",
        "delegate_task",
        "plan_task",
        "review_work",
        "explore",
        "crawl_research",
        "human_input",
        "computer_use",
    })

    def __post_init__(self) -> None:
        if not self.allowed_tools:
            try:
                from kohaku.agent.capabilities import role_capabilities

                self.allowed_tools = role_capabilities(self.role).tools
            except ValueError:
                # An unregistered role with no explicit tools remains empty
                # and therefore fails closed for every call.
                self.allowed_tools = frozenset()
        self.allowed_tools = frozenset(
            name for name in self.allowed_tools if isinstance(cast(object, name), str) and name
        )

    async def evaluate(
        self,
        *,
        messages: list[dict[str, Any]],
        tool_calls: list[ToolCallRequest],
    ) -> ToolPolicyDecision:
        _ = messages
        if not tool_calls:
            return ToolPolicyDecision()

        reasons: list[str] = []
        blocked_tools: list[str] = []
        for tool_call in tool_calls:
            reason = self._blocked_reason(tool_call)
            if reason:
                reasons.append(reason)
                if isinstance(cast(object, tool_call.name), str) and tool_call.name not in blocked_tools:
                    blocked_tools.append(tool_call.name)

        if not reasons:
            return ToolPolicyDecision()

        # Keep this response deliberately free of approval language.  The
        # outer loop treats policy_blocked as terminal and only creates pending
        # approval state for approval_required.
        summary = "; ".join(dict.fromkeys(reasons))
        return ToolPolicyDecision(
            action="respond",
            stop_reason="policy_blocked",
            response=f"Blocked by delegated read-only policy: {summary}.",
            metadata={
                "policy": "delegated_read_only",
                "role": self.role,
                "blocked_tools": blocked_tools,
                "reasons": list(dict.fromkeys(reasons)),
                "requires_approval": False,
            },
            requires_approval=False,
        )

    def _blocked_reason(self, tool_call: ToolCallRequest) -> str | None:
        name = tool_call.name if isinstance(cast(object, tool_call.name), str) else ""
        if name not in self.allowed_tools:
            return f"tool {name or '<unknown>'!r} is not permitted"
        if name in self._NEVER_READ_ONLY:
            return f"tool {name!r} is state-changing and not permitted"

        arguments = tool_call.arguments
        if not isinstance(arguments, dict):
            return f"tool {name!r} supplied malformed arguments"

        if name == "agent_browser":
            from kohaku.agent.tools.agent_browser import classify_browser_action

            if cast(dict[object, object], arguments).get("working_dir") is not None:
                return "agent_browser caller working_dir override is not permitted"
            args = cast(dict[object, object], arguments).get("args")
            if not isinstance(args, (list, tuple)):
                return "agent_browser action is unknown"
            if classify_browser_action(cast(list[object] | tuple[object, ...], args)) != "read_navigation":
                return "agent_browser action is state-changing or unknown"
        elif name == "agent_device":
            from kohaku.agent.tools.agent_device import classify_device_action

            if cast(dict[object, object], arguments).get("working_dir") is not None:
                return "agent_device caller working_dir override is not permitted"
            args = cast(dict[object, object], arguments).get("args")
            if not isinstance(args, (list, tuple)):
                return "agent_device action is unknown"
            if classify_device_action(cast(list[object] | tuple[object, ...], args)) != "read_navigation":
                return "agent_device action is state-changing or unknown"
        elif name == "social_crawl":
            from kohaku.agent.tools.social_crawl import classify_crawler_action

            action = cast(dict[object, object], arguments).get("action")
            if not isinstance(action, str):
                return "social_crawl action is unknown"
            if classify_crawler_action(action) != "read_navigation":
                return "social_crawl action is state-changing or unknown"
        return None


@dataclass(frozen=True, slots=True)
class _EffectAssessment:
    reason: str | None = None
    edit_target: Path | None = None
    edit_binding: EditContentBinding | None = None
    exec_cwd: Path | None = None
    sandbox_exception: bool = False
    private_network_exception: bool = False
    save_exclusion_command: str | None = None
    refusal: str | ToolOutcome | None = None
    skip_auto_review: bool = False
    mcp_generation: str | None = None
    mcp_tool_metadata: dict[str, Any] | None = None
    mcp_authorized: bool = False


@dataclass(slots=True)
class RiskyActionPolicy(ToolPolicy):
    """Evaluate tool permissions, hard confinement guards, and exact-effect approvals."""

    workspace: Path
    # Retained descriptive inputs for internal compatibility. Neither public
    # booleans nor fingerprint sets authorize dispatch.
    approval_granted: bool = False
    context_manager: ContextRepoManager = field(default_factory=ContextRepoManager)
    approved_effect_ids: frozenset[str] = field(default_factory=frozenset)
    # init=True deliberately preserves this SAME sealed owner through the
    # occurrence-local dataclasses.replace used by captured MCP registries.
    effect_authority: EffectApprovalAuthority | None = field(
        default=None, repr=False, compare=False,
    )
    write_target_resolver: Callable[[str, str], Path | None] | None = field(
        default=None, repr=False, compare=False,
    )
    # The executor that starts a nested launch issues its own confinement
    # attestation. ``None`` resolves the executor registered for this workspace.
    launch_confinement_attestor: LaunchConfinementAttestor | None = field(
        default=None, repr=False, compare=False,
    )
    # Declarative tool permissions (profile + allow/ask/deny rules).
    # ``None`` retains legacy ``strict`` evaluation for direct callers/tests;
    # AgentLoop passes ``tools_config.permissions`` (default ``autonomous``).
    permissions: ToolPermissionsConfig | None = None
    # Live Sandbox predicate for this turn (managed mode without Full access).
    # Host-process tools stay available; in Sandbox, actions that cross the
    # Sandbox boundary ask first, regardless of profile, like exec exceptions.
    sandbox_active: Callable[[], bool] | None = field(default=None, repr=False, compare=False)
    full_access_active: Callable[[], bool] | None = field(default=None, repr=False, compare=False)
    _tools: ToolRegistry | None = field(default=None, repr=False, compare=False)
    _write_guard: WriteTargetGuard = field(init=False, repr=False, compare=False)
    _risky_calls: dict[str, tuple[str, str]] = field(
        default_factory=dict, init=False, repr=False, compare=False,
    )
    _blocked_calls: list[tuple[ToolCallRequest, ToolPolicyDecision]] = field(
        default_factory=list, init=False, repr=False, compare=False,
    )

    _LOCAL_DESTRUCTIVE_EXEC_PATTERNS = LOCAL_DESTRUCTIVE_EXEC_PATTERNS
    _EXTERNAL_EXEC_PATTERNS = EXTERNAL_EXEC_PATTERNS
    _RISKY_EXEC_PATTERNS = RISKY_EXEC_PATTERNS

    def __post_init__(self) -> None:
        self._write_guard = WriteTargetGuard(
            workspace=self.workspace,
            resolver=self.write_target_resolver,
        )

    def for_tools(self, tools: ToolRegistry) -> RiskyActionPolicy:
        def resolve_target(name: str, raw_path: str) -> Path | None:
            resolver = getattr(tools.get(name), "resolve_write_path", None)
            if not callable(resolver):
                return None
            resolved = cast(Callable[[str], str | Path], resolver)(raw_path)
            return Path(resolved).expanduser().resolve(strict=False)

        return replace(self, _tools=tools, write_target_resolver=resolve_target)

    def mutating_tool_names(self) -> set[str]:
        return {
            "write_file", "edit_file", "exec", "cron",
            "agent_browser", "agent_device", "human_input", "computer_use",
        }

    def batch_has_mutation(self, tool_calls: list[ToolCallRequest]) -> bool:
        return any(tc.name in self.mutating_tool_names() for tc in tool_calls)

    def blocked_approval_calls(self) -> list[tuple[ToolCallRequest, ToolPolicyDecision]]:
        return list(self._blocked_calls)

    async def evaluate(
        self,
        *,
        messages: list[dict[str, Any]],
        tool_calls: list[ToolCallRequest],
    ) -> ToolPolicyDecision:
        _ = messages
        self._blocked_calls.clear()
        if not tool_calls:
            return ToolPolicyDecision()

        self._write_guard.clear()
        self._risky_calls.clear()
        for tool_call in tool_calls:
            prepared = self._prepare_effect_call(tool_call)
            if prepared is None:
                continue  # Normal tool preparation reports the validation failure.
            assessment = self._assess(prepared)
            if isinstance(assessment, ToolPolicyDecision):
                return assessment
            if assessment.refusal is not None:
                continue  # Consent cannot make this operation admissible.
            reason = assessment.reason
            effect_id = self._effect_fingerprint(prepared, assessment)
            if self.effect_authority is not None and effect_id == self.effect_authority.effect_id:
                reason = reason or "repeat the previously approved risky action"
            if reason:
                self._risky_calls[tool_call.id] = (effect_id, reason)
                if self.effect_authority is None or not self.effect_authority.permits(effect_id):
                    self._blocked_calls.append((
                        prepared,
                        self._request_approval(
                            effect_id,
                            reason,
                            assessment.save_exclusion_command,
                            private_network_exception=assessment.private_network_exception,
                            skip_auto_review=assessment.skip_auto_review,
                            mcp_tool_metadata=assessment.mcp_tool_metadata,
                        ),
                    ))
        if self._blocked_calls:
            return self._blocked_calls[0][1]
        return ToolPolicyDecision()

    def authorize_dispatch(
        self, tool_call: ToolCallRequest, arguments: dict[str, Any],
        turn_context: TurnContext | None,
    ) -> ToolPolicyDecision:
        """Recheck prepared arguments and consume only at actual dispatch."""
        prepared = ToolCallRequest(id=tool_call.id, name=tool_call.name, arguments=arguments)
        assessed = self._risky_calls.get(tool_call.id)
        # Reprepare concrete edits, shell calls, and MCP wrappers after hooks.
        # Project selection, grants, file contents, and MCP generation can change after batch review.
        tool = self._tools.get(prepared.name) if self._tools is not None else None
        assessment = (
            self._assess(prepared, previous_reason=assessed[1] if assessed else None)
            if assessed is None or prepared.name in {"exec", "edit_file"} or isinstance(tool, MCPToolWrapper)
            else _EffectAssessment(reason=assessed[1])
        )
        if isinstance(assessment, ToolPolicyDecision):
            return assessment
        if assessment.refusal is not None:
            return ToolPolicyDecision(preflight_result=assessment.refusal)
        effect_id = self._effect_fingerprint(prepared, assessment)
        reason = assessment.reason
        if self.effect_authority is not None and effect_id == self.effect_authority.effect_id:
            reason = reason or "repeat the previously approved risky action"
        if reason is None:
            return ToolPolicyDecision(
                edit_binding=assessment.edit_binding,
                mcp_authorized=assessment.mcp_authorized,
            )
        live_authority = (
            turn_context.live_effect_approvals.pop(tool_call.id, None)
            if turn_context is not None else None
        )
        authority = live_authority or self.effect_authority
        if (
            (assessed is None or effect_id == assessed[0])
            and authority is not None
            and authority.consume(effect_id, turn_context)
        ):
            return ToolPolicyDecision(
                edit_binding=assessment.edit_binding,
                exec_cwd=assessment.exec_cwd,
                exec_unsandboxed=assessment.sandbox_exception,
                exec_private_network=assessment.private_network_exception,
                mcp_authorized=assessment.mcp_authorized,
                mcp_requires_fresh_generation=assessment.mcp_authorized,
            )
        return self._request_approval(
            effect_id,
            reason,
            assessment.save_exclusion_command,
            private_network_exception=assessment.private_network_exception,
            skip_auto_review=assessment.skip_auto_review,
            mcp_tool_metadata=assessment.mcp_tool_metadata,
        )

    def validate_write_target(self, tool_call: ToolCallRequest, tool: Any) -> str | None:
        """Recheck the assessed target through the tool immediately before dispatch."""
        error, _target = self.validate_write_target_binding(tool_call, tool)
        return str(error.content) if isinstance(error, ToolOutcome) else error

    def validate_write_target_binding(
        self,
        tool_call: ToolCallRequest,
        tool: Any,
        params: Any = None,
    ) -> tuple[str | ToolOutcome | None, Path | None]:
        """Recheck and return the assessed target for the mutation boundary."""
        return self._write_guard.validate_binding(tool_call, tool, params)

    def _effective_profile(self) -> PermissionProfile:
        return "strict" if self.permissions is None else self.permissions.profile

    def _is_full_access(self) -> bool:
        if self.full_access_active is not None:
            return bool(self.full_access_active())
        return current_full_access() is not None

    def _prepare_effect_call(self, call: ToolCallRequest) -> ToolCallRequest | None:
        tools = self._tools
        if tools is None:
            return call
        tool = tools.get(call.name)
        if tool is None:
            return None  # The request cannot approve a withheld or missing binding.
        if type(tool) not in {EditFileTool, ExecTool}:
            return call
        _, params, error = tools.prepare_call(call.name, call.arguments)
        if error is not None or not isinstance(params, dict):
            return None
        return replace(call, arguments=cast(dict[str, Any], params))

    def _assess(
        self, call: ToolCallRequest, *, previous_reason: str | None = None,
    ) -> _EffectAssessment | ToolPolicyDecision:
        if call.name == "edit_file":
            raw_path = str(call.arguments.get("path") or "")
            path = self._write_guard.assess(call, raw_path)
            if path is None:
                return _EffectAssessment()
            candidate = EditFileTool.prepare_edit(path, **call.arguments)
            if isinstance(candidate, str):
                return _EffectAssessment(refusal=candidate)
            explicit = match_explicit_rule(
                self.permissions, call, workspace=self.workspace, target_path=path,
            )
            if explicit == "deny":
                return self._refuse_denied_rule(call, target_path=path)
            if explicit == "allow":
                edit_reason: str | None = None
            elif explicit == "ask":
                edit_reason = (
                    self._risky_edit_reason(path, candidate, bool(call.arguments.get("replace_all")))
                    or f"edit {path.name}"
                )
            elif self._effective_profile() == "strict":
                edit_reason = self._risky_edit_reason(
                    path, candidate, bool(call.arguments.get("replace_all")),
                )
            else:
                edit_reason = None
            return _EffectAssessment(
                reason=edit_reason or previous_reason,
                edit_target=path,
                edit_binding=candidate.content_binding(),
            )

        tool = self._tools.get(call.name) if self._tools is not None else None
        if isinstance(tool, MCPToolWrapper):
            return self._assess_mcp(call, tool, previous_reason=previous_reason)
        sandbox_exception = False
        private_network_exception = False
        save_exclusion_command = None
        needs_exception_approval = False
        if call.name == "exec" and type(tool) is ExecTool:
            command, _ = tool.request_location(**call.arguments)
            if command:
                shell: str | None = call.arguments.get("shell")
                login: bool | None = call.arguments.get("login")
                sandbox_exception = tool.sandbox_exception_requested(
                    command, unsandboxed=call.arguments.get("unsandboxed") is True,
                    shell=shell, login=login,
                )
                needs_exception_approval = sandbox_exception and not tool.sandbox_exclusion_matches(
                    command, shell=shell, login=login,
                )
                private_network_exception = tool.private_network_approval_requested(command)
                if needs_exception_approval and not private_network_exception and not shell and not login:
                    save_exclusion_command = extract_saveable_sandbox_command(command)

        reason = self._risky_reason(
            call,
            sandbox_exception=sandbox_exception,
            needs_exception_approval=needs_exception_approval,
            private_network_exception=private_network_exception,
        )
        if isinstance(reason, ToolPolicyDecision):
            return reason
        reason = reason or previous_reason
        if (reason is not None or sandbox_exception or private_network_exception) and type(tool) is ExecTool:
            check = tool.approval_preflight(**call.arguments)
            if not isinstance(check, Path):
                return _EffectAssessment(refusal=check)
            return _EffectAssessment(
                reason=reason,
                exec_cwd=check,
                sandbox_exception=sandbox_exception,
                private_network_exception=private_network_exception,
                save_exclusion_command=save_exclusion_command,
            )
        return _EffectAssessment(reason=reason)

    def _risky_reason(
        self,
        tool_call: ToolCallRequest,
        *,
        sandbox_exception: bool = False,
        needs_exception_approval: bool = False,
        private_network_exception: bool = False,
    ) -> str | ToolPolicyDecision | None:
        profile = self._effective_profile()
        if tool_call.name == "exec":
            command, working_dir = ExecTool.request_location(**tool_call.arguments)
            if not command:
                return None
            launch_path = nested_launch_path(command)
            full_access_launch = launch_path == "shell" and current_full_access() is not None
            if launch_path is not None and not full_access_launch and (
                sandbox_exception or not launch_confinement_covers(
                    workspace=self.workspace,
                    command=command,
                    working_dir=working_dir,
                    launch_path=launch_path,
                    attestor=self.launch_confinement_attestor,
                )
            ):
                return self._refuse_launch(launch_path)
            explicit = match_explicit_rule(
                self.permissions, tool_call, workspace=self.workspace, command=command,
            )
            if explicit == "deny":
                return self._refuse_denied_rule(tool_call, detail=command)
            if private_network_exception:
                preview = " ".join(command.split())[:80]
                if sandbox_exception and (
                    sandbox_exec_risk_reason(command) is not None or needs_exception_approval
                ):
                    return (
                        "run outside Sandbox and access a private network URL: "
                        f"{preview}"
                    )
                return f"access a private network URL: {preview}"
            if sandbox_exception:
                risk = sandbox_exec_risk_reason(command)
                if risk is not None or needs_exception_approval:
                    return f"run outside Sandbox: {command.strip()[:80]}"
            if explicit == "allow":
                return None
            if explicit == "ask":
                return (
                    match_exec_risk_reason(command, include_local=True)
                    or f"run shell command: {command.strip()[:80]}"
                )
            if profile == "autonomous":
                return None
            if launch_path is not None:
                return "launch a nested agent with reduced sandbox or approval protections"
            return match_exec_risk_reason(command, include_local=(profile == "strict"))

        if tool_call.name == "write_file":
            raw_path = str(tool_call.arguments.get("path") or "")
            resolved = self._write_guard.assess(tool_call, raw_path)
            if resolved is None:
                return None
            explicit = match_explicit_rule(
                self.permissions, tool_call, workspace=self.workspace, target_path=resolved,
            )
            if explicit == "deny":
                return self._refuse_denied_rule(tool_call, target_path=resolved)
            if explicit == "allow":
                return None
            if explicit == "ask":
                return (
                    self._risky_write_reason(
                        raw_path, str(tool_call.arguments.get("content") or ""), resolved,
                    )
                    or f"write {resolved.name}"
                )
            if profile != "strict":
                return None
            return self._risky_write_reason(
                raw_path, str(tool_call.arguments.get("content") or ""), resolved,
            )

        explicit = match_explicit_rule(self.permissions, tool_call, workspace=self.workspace)
        if explicit == "deny":
            return self._refuse_denied_rule(tool_call)
        if explicit == "allow":
            return None
        if (crossing := self._sandbox_crossing_reason(tool_call)) is not None:
            return crossing

        if tool_call.name == "cron":
            return "schedule a recurring automation" if (explicit == "ask" or profile == "strict") else None
        if tool_call.name == "agent_browser":
            if explicit == "ask":
                return "perform a browser action"
            if profile == "autonomous":
                return None
            from kohaku.agent.tools.agent_browser import (
                classify_browser_action,
                is_workspace_screenshot,
            )

            args: object = tool_call.arguments.get("args") or []
            if classify_browser_action(args) != "read_navigation":
                if profile != "strict" and is_workspace_screenshot(
                    args,
                    self.workspace,
                    working_dir=tool_call.arguments.get("working_dir"),
                ):
                    return None
                return "perform a state-changing browser action"
            return None
        if tool_call.name == "agent_device":
            if explicit == "ask":
                return "perform a device action"
            if profile == "autonomous":
                return None
            from kohaku.agent.tools.agent_device import classify_device_action

            args = tool_call.arguments.get("args") or []
            if classify_device_action(args) != "read_navigation":
                return "perform a state-changing device action"
            return None
        if tool_call.name == "human_input":
            if explicit == "ask":
                return "perform a desktop input action"
            if profile == "autonomous":
                return None
            action = tool_call.arguments.get("action")
            if not isinstance(action, str) or action not in READ_ONLY_HUMAN_INPUT_ACTIONS:
                return "perform a state-changing desktop input action"
            return None
        return f"run tool {tool_call.name}" if explicit == "ask" else None

    def _sandbox_crossing_reason(self, tool_call: ToolCallRequest) -> str | None:
        """Ask before a host-process tool acts outside Sandbox.

        This replaces the old managed tool allowlist. Host-process tools stay
        visible and callable in a Sandbox chat. Read-only browsing and
        inspection run as they do in Full access, while actions that change
        state outside Sandbox need the user's approval for this turn.
        """
        if self.sandbox_active is None or not self.sandbox_active():
            return None
        tool = self._tools.get(tool_call.name) if self._tools is not None else None
        if tool is not None:
            host_process = tool.launches_host_process
        else:
            host_process = tool_call.name in _HOST_PROCESS_TOOL_NAMES or tool_call.name.startswith(
                "trend_vpn_",
            )
        if not host_process:
            return None
        name = tool_call.name
        if name == "agent_browser":
            from kohaku.agent.tools.agent_browser import (
                classify_browser_action,
                is_workspace_screenshot,
            )

            args: object = tool_call.arguments.get("args") or []
            if classify_browser_action(args) == "read_navigation":
                return None
            if is_workspace_screenshot(
                args,
                self.workspace,
                working_dir=tool_call.arguments.get("working_dir"),
            ):
                return None
            return "use the browser outside Sandbox (state-changing action)"
        if name == "agent_device":
            from kohaku.agent.tools.agent_device import classify_device_action

            if classify_device_action(tool_call.arguments.get("args") or []) == "read_navigation":
                return None
            return "control a device outside Sandbox (state-changing action)"
        if name == "human_input":
            action = tool_call.arguments.get("action")
            if isinstance(action, str) and action in READ_ONLY_HUMAN_INPUT_ACTIONS:
                return None
            return "control the desktop outside Sandbox"
        if name == "computer_use":
            # Full access by design (docs/computer-use/DESIGN.md §1, §8): no approval
            # prompt. Explicit `ask`/`deny` rules were already applied above.
            return None
        return f"run {name} outside Sandbox"

    def _assess_mcp(
        self,
        call: ToolCallRequest,
        tool: MCPToolWrapper,
        *,
        previous_reason: str | None = None,
    ) -> _EffectAssessment | ToolPolicyDecision:
        explicit = match_explicit_rule(self.permissions, call, workspace=self.workspace)
        if explicit == "deny":
            return self._refuse_denied_rule(call)
        if tool.access_mode == "read_only" and not tool.verified_read:
            return _EffectAssessment(
                refusal=ToolDenialResult(
                    "This connection permits only owner-selected read tools.",
                    kind=ToolDenialKind.MCP_ACCESS,
                ),
            )
        meta = tool.mcp_metadata
        desc = tool.description.strip()
        if len(desc) > 500:
            desc = desc[:499].rstrip() + "…"
        mcp_tool_info: dict[str, Any] = {
            "server_name": meta.server_name,
            "original_tool_name": meta.original_name,
            "tool_description": desc,
            "read_only_hint": meta.read_only_hint,
            "destructive_hint": meta.destructive_hint,
        }
        if explicit == "allow":
            return _EffectAssessment(
                reason=previous_reason,
                mcp_generation=tool.generation,
                mcp_tool_metadata=mcp_tool_info,
                mcp_authorized=True,
            )
        label = f"{meta.server_name}/{meta.original_name}"
        arguments: dict[str, object] = (
            cast(dict[str, object], call.arguments)
            if isinstance(call.arguments, dict)
            else {}
        )
        destructive = mcp_destructive_reason(
            meta.original_name,
            arguments,
            destructive_hint=meta.destructive_hint,
        )
        reason: str | None = None
        skip_auto_review = False
        if tool.access_mode == "always_ask":
            reason = f"run MCP tool {label}"
            skip_auto_review = True
        elif tool.access_mode == "ask_changes":
            if destructive is not None:
                reason = f"run destructive MCP tool {label}"
                skip_auto_review = True
            elif tool.verified_read or tool.safe_read_default:
                reason = f"run MCP tool {label}" if explicit == "ask" else None
            elif explicit == "ask":
                reason = f"run MCP tool {label}"
            elif self._is_full_access() and self._effective_profile() != "strict":
                reason = None
            else:
                reason = f"run MCP tool {label}"
        else:
            reason = f"run MCP tool {label}" if explicit == "ask" else None
        return _EffectAssessment(
            reason=reason or previous_reason,
            skip_auto_review=skip_auto_review,
            mcp_generation=tool.generation,
            mcp_tool_metadata=mcp_tool_info,
            mcp_authorized=True,
        )

    def _request_approval(
        self,
        effect_id: str,
        summary: str,
        save_exclusion_command: str | None = None,
        *,
        private_network_exception: bool = False,
        skip_auto_review: bool = False,
        mcp_tool_metadata: dict[str, Any] | None = None,
    ) -> ToolPolicyDecision:
        """One decision identifies one concrete effect, never an entire batch."""
        approval_id = uuid.uuid4().hex
        save_option = f"Save exclusion command: {save_exclusion_command}. " if save_exclusion_command else ""
        response = (
            "I'm about to take a risky action and want your approval first. "
            f"Planned action: {summary}. Approval ID: {approval_id}. "
            f"{save_option}"
            "Reply with the approval control to continue or deny."
        )
        return ToolPolicyDecision(
            action="respond",
            stop_reason=_APPROVAL_REQUIRED,
            response=response,
            metadata={
                "reasons": [summary],
                "summary": summary,
                "requires_approval": True,
                "approval_id": approval_id,
                "effect_id": effect_id or None,
                **({"save_exclusion_command": save_exclusion_command} if save_exclusion_command else {}),
                **({"private_network_exception": True} if private_network_exception else {}),
                **({"skip_auto_review": True} if skip_auto_review else {}),
                **({"mcp_tool": mcp_tool_metadata} if mcp_tool_metadata else {}),
            },
            requires_approval=True,
        )

    def _refuse_launch(self, launch_path: str) -> ToolPolicyDecision:
        """Typed refusal that precedes every process start for this launch."""
        summary = (
            "launch a nested agent with reduced sandbox or approval protections without "
            "proven outer confinement and process ownership"
        )
        return ToolPolicyDecision(
            action="respond",
            stop_reason=_POLICY_BLOCKED,
            response=(
                "I cannot start that nested agent launch. Its settings reduce the sandbox "
                "or approval protection, and this launch path cannot prove outer "
                "confinement and process ownership. Use the agent's default protection, "
                "or run it inside a confined shell this executor owns."
            ),
            metadata={
                "reason_id": _LAUNCH_CONFINEMENT_UNPROVEN,
                "reasons": [summary],
                "summary": summary,
                "launch_path": launch_path,
                "requires_approval": False,
            },
            requires_approval=False,
        )

    def _refuse_denied_rule(
        self,
        tool_call: ToolCallRequest,
        *,
        target_path: Path | None = None,
        detail: str | None = None,
    ) -> ToolPolicyDecision:
        target_label = (
            target_path.name
            if target_path is not None
            else (detail.strip()[:80] if detail else tool_call.name)
        )
        summary = f"tool {tool_call.name!r} ({target_label}) is denied by permission rules"
        return ToolPolicyDecision(
            action="respond",
            stop_reason=_POLICY_BLOCKED,
            response=f"Blocked by permission policy: {summary}.",
            metadata={
                "reason_id": "permission_rule_denied",
                "reasons": [summary],
                "summary": summary,
                "tool": tool_call.name,
                "requires_approval": False,
            },
            requires_approval=False,
        )

    def _effect_fingerprint(
        self, tool_call: ToolCallRequest, assessment: _EffectAssessment | None = None,
    ) -> str:
        arguments = (
            cast(dict[str, Any], tool_call.arguments)
            if isinstance(tool_call.arguments, dict) else {}
        )
        payload: dict[str, Any] = {
            "name": tool_call.name,
            "arguments": arguments,
        }
        if tool_call.name in {"write_file", "edit_file"}:
            raw_path = str(arguments.get("path") or "")
            target = (
                assessment.edit_target
                if assessment is not None and assessment.edit_target
                else self._write_guard.resolve(tool_call.name, raw_path)
            )
            if target is not None:
                payload["target"] = str(target)
        if assessment is not None:
            if assessment.edit_binding is not None:
                payload["edit_content"] = assessment.edit_binding
            if assessment.exec_cwd is not None:
                payload["cwd"] = str(assessment.exec_cwd)
            if assessment.sandbox_exception:
                payload["exec_unsandboxed"] = True
            if assessment.private_network_exception:
                payload["exec_private_network"] = True
            if assessment.mcp_generation:
                payload["mcp_generation"] = assessment.mcp_generation
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _changed_line_count(self, before: str, after: str) -> tuple[int, int]:
        return changed_line_count(before, after)

    def _is_large_replacement(self, before: str, after: str) -> bool:
        return is_large_replacement(before, after)

    def _risky_write_reason(
        self,
        raw_path: str,
        new_content: str,
        resolved_path: Path | None = None,
    ) -> str | None:
        if not raw_path:
            return None
        path = resolved_path or self._write_guard.resolve_workspace_path(raw_path)
        if is_agent_state_file(path) or is_autonomous_managed_path(self.context_manager, path):
            return None
        if not path.exists() or not path.is_file():
            return None
        try:
            old_content = path.read_text(encoding="utf-8")
        except Exception:
            return f"overwrite existing file {path.name}"
        if is_large_replacement(old_content, new_content):
            return f"overwrite a large portion of {path.name}"
        return None

    def _risky_edit_reason(
        self, path: Path, candidate: EditCandidate, replace_all: bool,
    ) -> str | None:
        if is_agent_state_file(path) or is_autonomous_managed_path(self.context_manager, path):
            return None
        if replace_all:
            return f"apply a bulk replace in {path.name}"
        if candidate.before is None:
            return None
        if is_large_replacement(
            candidate.before.decode("utf-8"), candidate.after.decode("utf-8"),
        ):
            return f"edit a large portion of {path.name}"
        return None
