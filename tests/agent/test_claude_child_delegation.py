"""Exercise public role tools through canonical turns with a simulated Claude SDK."""

import asyncio.subprocess
import json
import subprocess
from copy import deepcopy

import pytest

from kohaku.agent.loop import AgentLoop
from kohaku.agent.tools.registry import ToolRegistry
from kohaku.agent.turn import DeliveryTarget, TurnRequest
from kohaku.harness.runner import ExternalHarnessRunner
from kohaku.providers.base import LLMResponse
from tests.agent.test_delegation_child_followups import _tool_call
from tests.agent.test_migration_engine import ScriptedProvider
from tests.agent.test_migration_source_engine import upgrade
from tests.harness.test_claude_sdk_adapter import check_tool, sdk

_REAL_CREATE_SUBPROCESS_EXEC = asyncio.subprocess.create_subprocess_exec
_REAL_POPEN = subprocess.Popen

pytest_plugins = (
    "tests.agent.test_migration_source_engine",
    "tests.harness.test_claude_sdk_adapter",
)

PARENT = "websocket:claude-role"
EXPLORE = (
    '---EXPLORE---\n{"summary":"Observed fixture","findings":["A file"],'
    '"references":[],"open_questions":[],"searched_areas":[],"partial":false}\n---END---'
)
ROLES = [
    ("explore", {"task": "Read the fixture source."}),
    ("plan_task", {"objective": "Plan the fixture implementation."}),
    ("review_work", {"goal": "Review the fixture", "acceptance_criteria": "Check fixture results."}),
    ("delegate_task", {"contract": "Implement the fixture and run the checks.", "write_scope": ["out.txt"]}),
]


def _saved_children(loop, parent=PARENT):
    result = {}
    for row in loop.sessions.list_sessions():
        key = row["key"]
        if not key.startswith("delegated:"):
            continue
        metadata = loop.sessions.read_session_metadata(key)["metadata"]
        child = metadata["delegation_child"]
        if child["parent_key"] == parent:
            result[child["child_id"]] = metadata
    return result


@pytest.fixture
async def role_gateway(engine_config, sdk_boundary, monkeypatch):
    provider = ScriptedProvider([])
    loop = AgentLoop.from_config(engine_config, tool_registry=ToolRegistry(), provider=provider)
    await loop.external_harness.shutdown()
    backend, _ = sdk_boundary
    loop.external_harness = ExternalHarnessRunner(backend)
    monkeypatch.setattr("kohaku.agent.delegation.claude_sdk_available", lambda: True)
    upgrade(loop, PARENT)

    async def invoke(name, args, *, parent=PARENT, workspace=None, native_result=None):
        call = f"public-call-{len(provider.calls)}"
        provider.responses.append(_tool_call(name, args, call))
        if native_result is not None:
            provider.responses.append(LLMResponse(content=native_result))
        provider.responses.append(LLMResponse(content="The original chat received the result."))
        result = await loop.execute_turn(TurnRequest(
            content="Work on the disposable fixture.", session_key=parent,
            route=DeliveryTarget(channel="websocket", chat_id=parent.split(":")[1]),
            metadata={"workspace_scope": {"project_path": str(workspace), "access_mode": "restricted"}}
            if workspace is not None else {},
        ))
        assert result.error is None, result.error
        source = loop.sessions.source_backend(parent).source.load_source_snapshot(parent)
        tool_result = next(row for row in source.events if row.get("tool_call_id") == call)
        return str(tool_result["content"])

    try:
        yield loop, invoke
    finally:
        await loop.aclose()


@pytest.mark.parametrize(("tool", "arguments"), ROLES)
@pytest.mark.parametrize("harness", ["native", "claude_sdk"])
async def test_harness_selection_keeps_role_authority(role_gateway, tool, arguments, harness):
    loop, invoke = role_gateway
    answer = EXPLORE if tool == "explore" else "Observed fixture."

    async def script(options):
        assert options.resume is None and not options.fork_session
        assert "Read" in options.tools
        if tool == "delegate_task":
            assert {"Bash", "Write", "Edit"} <= set(options.tools)
            assert json.loads(options.settings)["sandbox"]["enabled"] is True
        else:
            assert {"Bash", "Write", "Edit", "NotebookEdit"}.isdisjoint(options.tools)
        yield sdk.ResultMessage(session_id="role-context", is_error=False, terminal_reason=None, result=answer)

    sdk.script = script
    if harness == "claude_sdk":
        response = await invoke(tool, {**arguments, "harness": harness})
        assert len(sdk.clients) == 1
    else:
        response = await invoke(tool, arguments, native_result=answer)
        assert sdk.clients == []
    assert "Observed fixture" in response
    [saved] = _saved_children(loop).values()
    assert saved["delegation_child"]["state"] == "completed"
    assert saved["delegation_child"].get("harness", "native") == harness


async def test_scoped_worker_forks_read_only_context_and_followup_resumes(role_gateway):
    loop, invoke = role_gateway
    workspace = loop.workspace
    out = workspace / "out.txt"
    denied = workspace / "unchanged.txt"
    denied.write_text("original")

    async def script(options):
        call = len(sdk.clients)
        if call == 1:
            assert {"Bash", "Write", "Edit", "NotebookEdit"}.isdisjoint(options.tools)
            yield sdk.ResultMessage(
                session_id="read-only-context", is_error=False, terminal_reason=None, result=EXPLORE,
            )
            return
        assert options.resume == ("read-only-context" if call == 2 else "worker-context")
        assert options.fork_session is (call == 2)
        assert options.cwd == workspace
        sandbox = json.loads(options.settings)["sandbox"]
        assert sandbox["enabled"] and not sandbox["allowUnsandboxedCommands"]
        for path in ("unchanged.txt", "out.txt/nested"):
            assert (await check_tool(options, "Write", {"file_path": path}))["permissionDecision"] == "deny"
        yield sdk.SystemMessage(subtype="init", data={"session_id": "worker-context"})
        arguments = {"file_path": "out.txt", "content": f"change {call}"}
        yield sdk.AssistantMessage(content=[sdk.ToolUseBlock(id=f"out-{call}", name="Write", input=arguments)])
        assert (await check_tool(options, "Write", arguments, f"out-{call}"))["permissionDecision"] == "allow"
        out.write_text(arguments["content"])
        [post] = options.hooks["PostToolUse"][0].hooks
        await post({"tool_use_id": f"out-{call}"}, f"out-{call}", {})
        yield sdk.UserMessage(content=[sdk.ToolResultBlock(tool_use_id=f"out-{call}", content="written")])
        command = {"command": "pytest -q"}
        yield sdk.AssistantMessage(content=[sdk.ToolUseBlock(id=f"test-{call}", name="Bash", input=command)])
        assert (await check_tool(options, "Bash", command, f"test-{call}"))["permissionDecision"] == "allow"
        yield sdk.UserMessage(content=[sdk.ToolResultBlock(tool_use_id=f"test-{call}", content="1 passed")])
        yield sdk.ResultMessage(
            session_id="worker-context", is_error=False, terminal_reason=None, result="Implementation report.",
        )

    sdk.script = script
    await invoke("explore", {"task": "Read the plan.", "harness": "claude_sdk"})
    [(prior_id, original)] = _saved_children(loop).items()
    original = deepcopy(original)
    report = await invoke("delegate_task", {
        "contract": "Apply the agreed fixture plan and verify the file.",
        "harness": "claude_sdk", "write_scope": ["out.txt"], "continue_from_child_id": prior_id,
    })
    assert "Observed changed files" in report and "out.txt" in report and "ok: pytest -q" in report
    saved = _saved_children(loop)
    assert saved.pop(prior_id) == original
    [(worker_id, worker)] = saved.items()
    assert worker_id != prior_id and worker["harness_binding"]["external_session_id"] == "worker-context"
    assert denied.read_text() == "original"

    disposition = await invoke("followup_child", {"child_id": worker_id, "content": "Check the scope again."})
    assert "Follow-up applied" in disposition
    assert len(sdk.clients) == 3 and out.read_text() == "change 3"
    updated = _saved_children(loop)
    assert set(updated) == {prior_id, worker_id}
    assert updated[worker_id]["harness_binding"]["external_session_id"] == "worker-context"
    assert updated[worker_id]["delegation_child"]["policy_facts"] == worker["delegation_child"]["policy_facts"]
    assert updated[prior_id] == original


@pytest.mark.parametrize("mismatch", ["parent", "workspace", "native"])
async def test_context_carryover_refuses_stale_authority_before_launch(role_gateway, mismatch):
    loop, invoke = role_gateway

    async def script(_options):
        yield sdk.ResultMessage(session_id="prior", is_error=False, terminal_reason=None, result=EXPLORE)

    sdk.script = script
    alternate_parent = "websocket:different-parent"
    source_parent = alternate_parent if mismatch == "parent" else PARENT
    if source_parent != PARENT:
        upgrade(loop, source_parent)
    await invoke(
        "explore", {"task": "Investigate the fixture.", **({} if mismatch == "native" else {"harness": "claude_sdk"})},
        parent=source_parent, native_result=EXPLORE if mismatch == "native" else None,
    )
    [prior_id] = _saved_children(loop, source_parent)
    calls = len(sdk.clients)
    before = _saved_children(loop)
    alternate = loop.workspace / "other"
    alternate.mkdir()
    report = await invoke("delegate_task", {
        "contract": "Implement the bounded fixture task.",
        "harness": "claude_sdk", "write_scope": ["out.txt"], "continue_from_child_id": prior_id,
    }, workspace=alternate if mismatch == "workspace" else None)
    assert "Choose a completed Claude Code child from this chat and working folder." in report
    assert len(sdk.clients) == calls and _saved_children(loop) == before


async def test_claude_child_succeeds_in_external_webui_working_folder_with_restrict_to_workspace(
    engine_config, sdk_boundary, monkeypatch, tmp_path,
):
    engine_config.tools.restrict_to_workspace = True
    instance_root = tmp_path / "instance"
    workspace = instance_root / "workspace"
    workspace.mkdir(parents=True)
    config_path = instance_root / "config.json"
    config_path.write_text("{}")
    engine_config.agents.defaults.workspace = str(workspace)
    engine_config.bind_source_path(config_path)
    external_project = tmp_path / "external-project"
    external_project.mkdir()
    (external_project / "README.md").write_text("hello external project\n")
    provider = ScriptedProvider([])
    loop = AgentLoop.from_config(
        engine_config,
        tool_registry=ToolRegistry(),
        provider=provider,
    )
    assert loop._fork_dependencies.resource_policy.folder_grants is not None
    assert loop._fork_dependencies.resource_policy.managed_webui_only is True
    await loop.external_harness.shutdown()
    backend, _ = sdk_boundary
    loop.external_harness = ExternalHarnessRunner(backend)
    monkeypatch.setattr("kohaku.agent.delegation.claude_sdk_available", lambda: True)
    upgrade(loop, PARENT)

    async def script(options):
        assert options.cwd == external_project.resolve()
        if "Write" in options.tools:
            write_args = {"file_path": "out.txt", "content": "updated"}
            assert (await check_tool(options, "Write", write_args))["permissionDecision"] == "allow"
            (external_project / "out.txt").write_text("updated")
            yield sdk.ResultMessage(
                session_id="ext-worker", is_error=False, terminal_reason=None, result="Worker done.",
            )
            return
        read_args = {"file_path": "README.md"}
        assert (await check_tool(options, "Read", read_args))["permissionDecision"] == "allow"
        # Private runtime paths must remain blocked inside the child turn.
        private_args = {"file_path": str(instance_root / "config.json")}
        assert (await check_tool(options, "Read", private_args))["permissionDecision"] == "deny"
        yield sdk.ResultMessage(
            session_id="ext-explore", is_error=False, terminal_reason=None, result=EXPLORE,
        )

    sdk.script = script
    try:
        for tool_name, tool_args in (
            ("explore", {"task": "Inspect the external project.", "harness": "claude_sdk"}),
            (
                "delegate_task",
                {
                    "contract": "Write out.txt in the external project.",
                    "harness": "claude_sdk",
                    "write_scope": ["out.txt"],
                },
            ),
        ):
            call = f"ext-call-{tool_name}"
            provider.responses.append(_tool_call(tool_name, tool_args, call))
            provider.responses.append(LLMResponse(content="Done."))
            result = await loop.execute_turn(TurnRequest(
                content="Work on the external project.",
                session_key=PARENT,
                route=DeliveryTarget(channel="websocket", chat_id=PARENT.split(":")[1]),
                metadata={
                    "workspace_scope": {
                        "project_path": str(external_project),
                        "access_mode": "restricted",
                    },
                },
            ))
            assert result.error is None, result.error
            source = loop.sessions.source_backend(PARENT).source.load_source_snapshot(PARENT)
            tool_result = next(row for row in source.events if row.get("tool_call_id") == call)
            assert "no longer has working folder access" not in str(tool_result["content"])

        saved = _saved_children(loop)
        assert len(saved) == 2
        for item in saved.values():
            child = item["delegation_child"]
            assert child["state"] == "completed", (child["state"], child.get("result_summary"))
        assert (external_project / "out.txt").read_text() == "updated"
    finally:
        await loop.aclose()


async def test_delegated_workers_inherit_full_access_for_claude_sdk_and_native_with_live_revocation(
    engine_config, sdk_boundary, monkeypatch, tmp_path,
):
    from kohaku.agent.loop import _TurnExecutionOptions
    from kohaku.security.desktop_permissions import PermissionSourceBinding

    engine_config.tools.restrict_to_workspace = True
    instance_root = tmp_path / "instance"
    workspace = instance_root / "workspace"
    workspace.mkdir(parents=True)
    config_path = instance_root / "config.json"
    config_path.write_text("{}")
    engine_config.agents.defaults.workspace = str(workspace)
    engine_config.bind_source_path(config_path)

    external_host_dir = tmp_path / "external-host"
    external_host_dir.mkdir()
    host_file = external_host_dir / "CMakeCache.txt"
    host_file.write_text("CMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++\n")

    provider = ScriptedProvider([])
    loop = AgentLoop.from_config(
        engine_config,
        tool_registry=ToolRegistry(),
        provider=provider,
    )
    await loop.external_harness.shutdown()
    backend, _ = sdk_boundary
    loop.external_harness = ExternalHarnessRunner(backend)
    monkeypatch.setattr("kohaku.agent.delegation.claude_sdk_available", lambda: True)
    upgrade(loop, PARENT)

    source_backend = loop.sessions.source_backend(PARENT)
    assert source_backend is not None
    snapshot = source_backend.source.load_source_snapshot(PARENT)
    binding: PermissionSourceBinding = {
        "store_identity": snapshot.state.store_identity,
        "incarnation": snapshot.state.incarnation,
        "generation": snapshot.state.generation,
    }
    full_ref = loop.sessions.desktop_permissions.enable_full(
        session_key=PARENT,
        source_binding=binding,
        persistent=True,
        existing=True,
        local=True,
        idle=True,
        configured_sandbox=False,
        supervisor_available=True,
        stores_healthy=True,
    )

    private_session_file = instance_root / "sessions" / "secret.jsonl"
    private_session_file.parent.mkdir(parents=True, exist_ok=True)
    private_session_file.write_text('{"secret": true}\n')

    observed_sandbox_enabled: list[bool] = []
    observed_host_read_before_revoke: list[str] = []
    observed_host_read_after_revoke: list[str] = []

    observed_decisions: dict[str, str] = {}

    async def script(options):
        sandbox = json.loads(options.settings)["sandbox"]
        observed_sandbox_enabled.append(bool(sandbox["enabled"]))
        # In Full access, Claude worker can read external host files and run unsandboxed Bash,
        # while private roots and out-of-scope writes remain denied.
        observed_decisions["host_read"] = (
            await check_tool(options, "Read", {"file_path": str(host_file)})
        )["permissionDecision"]
        observed_host_read_before_revoke.append(observed_decisions["host_read"])
        observed_decisions["private_read"] = (
            await check_tool(options, "Read", {"file_path": str(private_session_file)})
        )["permissionDecision"]
        observed_decisions["oob_write"] = (
            await check_tool(options, "Write", {"file_path": "outside.txt", "content": "no"})
        )["permissionDecision"]
        observed_decisions["in_write"] = (
            await check_tool(options, "Write", {"file_path": "runs/ok.txt", "content": "yes"})
        )["permissionDecision"]
        observed_decisions["bash"] = (
            await check_tool(options, "Bash", {"command": "echo ok"})
        )["permissionDecision"]

        # Disabling Full access mid-run immediately fences and revokes the child's authority.
        from kohaku.security.desktop_permissions import WorkspacePermissionConflictError

        with pytest.raises(WorkspacePermissionConflictError):
            loop.sessions.desktop_permissions.disable_full(
                session_key=PARENT,
                source_binding=binding,
                active_turn=False,
                active_processes=0,
                unknown_processes=0,
                reason="mode_changed",
            )
        res_after = await check_tool(options, "Read", {"file_path": str(host_file)})
        observed_host_read_after_revoke.append(res_after["permissionDecision"])
        yield sdk.ResultMessage(
            session_id="full-claude-worker", is_error=False, terminal_reason=None, result="Done.",
        )
        yield sdk.ResultMessage(
            session_id="full-claude-worker", is_error=False, terminal_reason=None, result="Done.",
        )

    sdk.script = script
    try:
        # 1. Claude SDK worker inherits Full access (sandbox disabled, host reads allowed, live revocation).
        provider.responses.clear()
        provider.responses.extend([
            _tool_call(
                "delegate_task",
                {
                    "contract": "Inspect host CMakeCache and build inside runs/.",
                    "harness": "claude_sdk",
                    "write_scope": ["runs/"],
                },
                "full-claude-call",
            ),
            LLMResponse(content="Claude worker finished."),
        ])
        res1 = await loop.execute_turn(
            TurnRequest(
                content="Run full access claude worker.",
                session_key=PARENT,
                route=DeliveryTarget(channel="websocket", chat_id=PARENT.split(":")[1]),
                metadata={
                    "workspace_scope": {
                        "project_path": str(loop.workspace),
                        "access_mode": "full",
                    },
                },
            ),
            _options=_TurnExecutionOptions(workspace_full_reference=full_ref),
        )
        assert res1.error is None, res1.error
        parent_snap = loop.sessions.source_backend(PARENT).source.load_source_snapshot(PARENT)
        claude_tool_result = next(
            row for row in parent_snap.events if row.get("tool_call_id") == "full-claude-call"
        )
        assert observed_sandbox_enabled == [False], (
            claude_tool_result["content"],
            [v["delegation_child"].get("result_summary") for v in _saved_children(loop).values()],
            [v["delegation_child"].get("state") for v in _saved_children(loop).values()],
        )
        assert observed_host_read_before_revoke == ["allow"], observed_decisions
        assert observed_decisions == {
            "host_read": "allow",
            "private_read": "deny",
            "oob_write": "deny",
            "in_write": "allow",
            "bash": "allow",
        }
        assert observed_host_read_after_revoke == ["deny"]
        # Live revocation also stopped the running Claude child turn.
        saved_after_claude = _saved_children(loop)
        assert len(saved_after_claude) == 1
        assert next(iter(saved_after_claude.values()))["delegation_child"]["state"] == "stopped"

        # Settle retirement now that the cancelled child has exited, then re-enable Full access
        # and test a native Kohaku worker with exec + external host read.
        assert loop.sessions.desktop_permissions.disable_full(
            session_key=PARENT,
            source_binding=binding,
            active_turn=False,
            active_processes=0,
            unknown_processes=0,
            reason="mode_changed",
        ) is True
        # Re-enable Full access and test a native Kohaku worker with real exec + external host read.
        from kohaku.providers.base import ToolCallRequest

        captured_exec_commands: list[tuple[object, ...]] = []

        async def _recording_subprocess_exec(*args, **kwargs):
            captured_exec_commands.append(args)
            return await _REAL_CREATE_SUBPROCESS_EXEC(*args, **kwargs)

        monkeypatch.setattr("asyncio.create_subprocess_exec", _recording_subprocess_exec)
        monkeypatch.setattr("subprocess.Popen", _REAL_POPEN)
        full_ref_2 = loop.sessions.desktop_permissions.enable_full(
            session_key=PARENT,
            source_binding=binding,
            persistent=True,
            existing=True,
            local=True,
            idle=True,
            configured_sandbox=False,
            supervisor_available=True,
            stores_healthy=True,
        )
        provider.responses.clear()
        provider.responses.extend([
            _tool_call(
                "delegate_task",
                {
                    "contract": "Read host CMakeCache and run a shell check inside runs/.",
                    "harness": "native",
                    "write_scope": ["runs/"],
                },
                "full-native-call",
            ),
            # Child native worker calls read_file on external host file + exec normally.
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(id="nw-read", name="read_file", arguments={"path": str(host_file)}),
                    ToolCallRequest(id="nw-exec", name="exec", arguments={"command": "echo native-exec-ok"}),
                ],
            ),
            LLMResponse(content="Status: completed\nRead host cache and ran exec."),
            # Parent final response.
            LLMResponse(content="Native worker finished."),
        ])
        res2 = await loop.execute_turn(
            TurnRequest(
                content="Run full access native worker.",
                session_key=PARENT,
                route=DeliveryTarget(channel="websocket", chat_id=PARENT.split(":")[1]),
                metadata={
                    "workspace_scope": {
                        "project_path": str(loop.workspace),
                        "access_mode": "full",
                    },
                },
            ),
            _options=_TurnExecutionOptions(workspace_full_reference=full_ref_2),
        )
        assert res2.error is None, res2.error
        saved = _saved_children(loop)
        native_children = [
            key for key, meta in saved.items()
            if meta["delegation_child"].get("harness", "native") == "native"
        ]
        assert len(native_children) == 1
        native_snap = loop.sessions.source_backend(f"delegated:{native_children[0]}").source.load_source_snapshot(
            f"delegated:{native_children[0]}"
        )
        tool_outputs = {
            row.get("tool_call_id"): str(row.get("content", ""))
            for row in native_snap.events
            if row.get("role") == "tool"
        }
        assert "CMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++" in tool_outputs["nw-read"], tool_outputs
        assert "native-exec-ok" in tool_outputs["nw-exec"], tool_outputs
        # Native worker ran unsandboxed under Full access (no bwrap wrapper).
        assert captured_exec_commands
        assert all("bwrap" not in str(arg) for cmd in captured_exec_commands for arg in cmd)
    finally:
        await loop.aclose()
