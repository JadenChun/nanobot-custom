"""Unit tests for LoopbackMCPBridge, ACPClient, and AntigravityACPBackend."""

from __future__ import annotations

import base64
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import aiohttp
import pytest

from kohaku.harness.antigravity_acp import AntigravityACPBackend
from kohaku.harness.backend import (
    ExternalBridgedTool,
    ExternalReasoning,
    ExternalSessionStarted,
    ExternalText,
    ExternalToolCall,
    ExternalToolIntent,
    ExternalToolPolicy,
    ExternalToolResult,
    ExternalTurnFinished,
    ExternalTurnRequest,
)
from kohaku.harness.mcp_bridge import LoopbackMCPBridge


@pytest.mark.asyncio
async def test_loopback_mcp_bridge_auth_and_tools():
    called: list[tuple[str, dict[str, object]]] = []

    async def execute(name: str, args: dict[str, object]) -> dict[str, object]:
        called.append((name, args))
        return {"content": [{"type": "text", "text": f"pong:{args.get('x')}"}], "is_error": False}

    bridge = LoopbackMCPBridge(
        (
            ExternalBridgedTool(
                name="kohaku_ping",
                description="Ping tool",
                parameters={"type": "object", "properties": {"x": {"type": "string"}}},
            ),
        ),
        execute,
    )
    await bridge.start()
    try:
        async with aiohttp.ClientSession() as session:
            # Missing token -> 401
            async with session.post(bridge.url, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}) as r:
                assert r.status == 401

            headers = {"Authorization": f"Bearer {bridge.auth_token}"}
            async with session.post(
                bridge.url,
                headers=headers,
                json={"jsonrpc": "2.0", "id": 1, "method": "server/discover"},
            ) as r:
                assert r.status == 200
                assert (await r.json())["result"] == {}

            async with session.post(
                bridge.url,
                headers=headers,
                json={"jsonrpc": "2.0", "id": 2, "method": "initialize"},
            ) as r:
                assert r.status == 200
                assert (await r.json())["result"]["serverInfo"]["name"] == "kohaku"

            async with session.post(
                bridge.url,
                headers=headers,
                json={"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            ) as r:
                tools = (await r.json())["result"]["tools"]
                assert [t["name"] for t in tools] == ["kohaku_ping"]

            async with session.post(
                bridge.url,
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "kohaku_ping", "arguments": {"x": "42"}},
                },
            ) as r:
                result = (await r.json())["result"]
                assert result["isError"] is False
                assert result["content"][0]["text"] == "pong:42"

            async with session.post(
                bridge.url,
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "unknown_tool", "arguments": {}},
                },
            ) as r:
                result = (await r.json())["result"]
                assert result["isError"] is True
        assert called == [("kohaku_ping", {"x": "42"})]
    finally:
        await bridge.close()


def _write_fake_agy_script(path: Path) -> Path:
    script = path / "fake_agy.py"
    script.write_text(
        """#!/usr/bin/env python3
import json, sys
from pathlib import Path

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()

config_modes = []
for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": 1}})
    elif method == "session/resume":
        if msg["params"]["sessionId"] == "expired-sid":
            send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32004, "message": "not found"}})
        else:
            send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": msg["params"]["sessionId"]}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": req_id, "result": {"sessionId": "new-sid-1"}})
    elif method == "session/set_config_option":
        if msg["params"].get("configId") == "mode":
            config_modes.append(msg["params"].get("value"))
        send({"jsonrpc": "2.0", "id": req_id, "result": {"configOptions": []}})
    elif method == "session/prompt":
        with open(__file__ + ".jsonl", "a") as prompts:
            print(json.dumps(msg["params"]["prompt"]), file=prompts)
        sid = msg["params"]["sessionId"]
        scenario = Path(__file__ + ".scenario")
        if scenario.exists():
            for step in json.loads(scenario.read_text()):
                if "permission" in step:
                    send({"jsonrpc": "2.0", "id": "perm", "method": "session/request_permission",
                          "params": {"sessionId": sid, "toolCall": step["permission"], "options": [
                              {"optionId": "always", "kind": "allow_always"},
                              {"optionId": "never", "kind": "reject_always"},
                              {"optionId": "yes", "kind": "allow_once"},
                              {"optionId": "no", "kind": "reject_once"},
                          ]}})
                    reply = json.loads(sys.stdin.readline())["result"]["outcome"]
                    with open(__file__ + ".replies", "a") as replies:
                        print(reply["optionId"], file=replies)
                    continue
                send({"jsonrpc": "2.0", "method": "session/update",
                      "params": {"sessionId": sid, "update": step}})
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
            continue
        send({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": sid, "update": {
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": "thinking..."},
            }},
        })
        # 1) Kohaku MCP call -> should auto-allow without invoking parent approve()
        send({
            "jsonrpc": "2.0", "id": "perm-mcp", "method": "session/request_permission",
            "params": {
                "sessionId": sid,
                "toolCall": {
                    "toolCallId": "tc-mcp", "name": "call_mcp_tool",
                    "args": {"ServerName": "kohaku", "ToolName": "notes", "Arguments": {"action": "list"}},
                },
                "options": [
                    {"optionId": "allow", "kind": "allow_once"},
                    {"optionId": "deny", "kind": "reject_once"},
                ],
            },
        })
        mcp_reply = json.loads(sys.stdin.readline())
        assert mcp_reply["result"]["outcome"]["optionId"] == "allow"

        # 2) Non-MCP shell command -> should ask parent approve() (or auto-deny in read-only mode)
        send({
            "jsonrpc": "2.0", "id": "perm-cmd", "method": "session/request_permission",
            "params": {
                "sessionId": sid,
                "toolCall": {
                    "toolCallId": "tc-cmd", "name": "run_command",
                    "args": {"CommandLine": "echo hi"}, "title": "Run echo",
                },
                "options": [
                    {"optionId": "allow", "kind": "allow_once"},
                    {"optionId": "deny", "kind": "reject_once"},
                ],
            },
        })
        cmd_reply = json.loads(sys.stdin.readline())
        outcome_id = cmd_reply["result"]["outcome"]["optionId"]

        send({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": sid, "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-mcp", "name": "call_mcp_tool",
                "args": {"ServerName": "kohaku", "ToolName": "notes", "Arguments": {"action": "list"}},
            }},
        })
        send({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": sid, "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-mcp", "status": "completed", "content": "done",
            }},
        })
        send({
            "jsonrpc": "2.0", "method": "session/update",
            "params": {"sessionId": sid, "update": {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": f"cmd={outcome_id};mode={config_modes[-1] if config_modes else ''}"},
            }},
        })
        send({
            "jsonrpc": "2.0", "id": req_id,
            "result": {
                "stopReason": "end_turn",
                "usage": {"inputTokens": 100, "outputTokens": 20, "cachedReadTokens": 10, "totalTokens": 120},
            },
        })
""",
        encoding="utf-8",
    )
    wrapper = path / "agy"
    wrapper.write_text(f"#!/usr/bin/env bash\nexec {sys.executable} {script} \"$@\"\n", encoding="utf-8")
    wrapper.chmod(0o755)
    return wrapper


def _make_turn_request(
    workspace: Path,
    *,
    policy: ExternalToolPolicy,
) -> ExternalTurnRequest:
    from kohaku.session.harness_binding import SessionHarnessBinding

    runtime = SimpleNamespace(
        model="antigravity/gemini-4-neon-high",
        provider=SimpleNamespace(provider_name="antigravity"),
        generation=SimpleNamespace(reasoning_effort=None),
    )
    return ExternalTurnRequest(
        session_key="websocket:chat-1",
        run_id="run-1",
        binding=SessionHarnessBinding("external", "antigravity_acp", None, None, 0),
        workspace=workspace,
        prompt="hello",
        runtime=cast(Any, runtime),
        hook=cast(Any, SimpleNamespace()),
        writer=cast(Any, SimpleNamespace()),
        is_authorized=lambda: True,
        policy=policy,
        usage_source="user",
        persist_session_binding=False,
    )


@pytest.mark.asyncio
async def test_antigravity_sends_image_only_with_its_caption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("kohaku.harness.antigravity_acp.record_llm_call", lambda *_: None)
    backend = AntigravityACPBackend(cli_path=str(_write_fake_agy_script(tmp_path)))
    image = tmp_path / "chart.png"
    image.write_bytes(base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="))
    req = _make_turn_request(tmp_path, policy=ExternalToolPolicy(mode="sandbox"))
    first = replace(req, prompt="Describe this chart", image_paths=(str(image),))
    second = replace(req, prompt="What day is it?", run_id="run-2")

    async def approve(*_args: Any):
        return "approve"

    proc = await backend.start(first, resume=None, fork_session=False)
    try:
        for turn in (first, second):
            async for _ in proc.run(turn, approve):
                pass
    finally:
        await proc.close()

    lines = (tmp_path / "fake_agy.py.jsonl").read_text().splitlines()
    initial, follow_up = map(json.loads, lines)
    assert {"type": "text", "text": first.prompt} in initial
    block, = [item for item in initial if item["type"] == "image"]
    assert block["mimeType"] == "image/png"
    assert base64.b64decode(block["data"]) == image.read_bytes()
    assert follow_up == [{"type": "text", "text": second.prompt}]


@pytest.mark.asyncio
async def test_antigravity_acp_stream_permissions_and_resume_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    wrapper = _write_fake_agy_script(tmp_path)
    recorded_usage: list[Any] = []
    monkeypatch.setattr("kohaku.harness.antigravity_acp.record_llm_call", recorded_usage.append)

    backend = AntigravityACPBackend(cli_path=str(wrapper))
    approvals_asked: list[ExternalToolCall] = []

    async def approve(call: ExternalToolCall, _reason: str, _allow_save: bool):
        approvals_asked.append(call)
        return "approve"

    # Expired resume falls back to session/new; kohaku MCP auto-allows; run_command asks approve()
    req = _make_turn_request(tmp_path, policy=ExternalToolPolicy(mode="sandbox"))
    proc = await backend.start(req, resume="expired-sid", fork_session=False)
    try:
        events = [event async for event in proc.run(req, approve)]
    finally:
        await proc.close()

    assert any(isinstance(e, ExternalSessionStarted) and e.session_id == "new-sid-1" for e in events)
    assert any(isinstance(e, ExternalReasoning) and e.text == "thinking..." for e in events)
    assert any(isinstance(e, ExternalToolIntent) and e.call.name == "notes" for e in events)
    assert any(isinstance(e, ExternalToolResult) and e.call_id == "tc-mcp" and not e.is_error for e in events)
    assert any(isinstance(e, ExternalText) and e.text == "cmd=allow;mode=default" for e in events)
    assert any(isinstance(e, ExternalTurnFinished) and not e.cancelled and not e.error for e in events)
    assert [c.name for c in approvals_asked] == ["run_command"]
    assert len(recorded_usage) == 1
    assert recorded_usage[0].usage.total_tokens == 120

    # Read-only mode (write_scope=()) keeps mode="default" (not "plan") so Kohaku MCP
    # tools remain usable, while auto-denying run_command without calling approve().
    approvals_asked.clear()
    read_only = tmp_path / "readonly"
    read_only.mkdir()
    ro_req = _make_turn_request(read_only, policy=ExternalToolPolicy(mode="sandbox", write_scope=()))
    ro_proc = await backend.start(ro_req, resume=None, fork_session=False)
    try:
        ro_events = [event async for event in ro_proc.run(ro_req, approve)]
    finally:
        await ro_proc.close()

    assert approvals_asked == []
    assert any(isinstance(e, ExternalText) and e.text == "cmd=deny;mode=default" for e in ro_events)


def test_record_usage_normalizes_non_cached_and_inclusive_input_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    from kohaku.harness.antigravity_acp import _record_usage

    recorded: list[Any] = []
    monkeypatch.setattr("kohaku.harness.antigravity_acp.record_llm_call", recorded.append)
    req = _make_turn_request(tmp_path, policy=ExternalToolPolicy(mode="sandbox"))

    # Non-cached inputTokens (live agy 1.6.1 format: cachedReadTokens > inputTokens)
    _record_usage(
        req,
        started_at_ms=1,
        duration_ms=10,
        raw_usage={
            "inputTokens": 19641,
            "cachedReadTokens": 26285,
            "outputTokens": 88,
            "totalTokens": 46014,
        },
        model="gemini-3-flash",
        finish_reason="stop",
    )
    assert recorded[-1].usage.input_tokens == 45926
    assert recorded[-1].usage.cache_read_tokens == 26285
    assert recorded[-1].usage.output_tokens == 88
    assert recorded[-1].usage.total_tokens == 46014

    # Inclusive inputTokens (already includes cache tokens)
    _record_usage(
        req,
        started_at_ms=2,
        duration_ms=12,
        raw_usage={
            "inputTokens": 30000,
            "cachedReadTokens": 10000,
            "outputTokens": 100,
            "totalTokens": 30100,
        },
        model="gemini-3-flash",
        finish_reason="stop",
    )
    assert recorded[-1].usage.input_tokens == 30000
    assert recorded[-1].usage.cache_read_tokens == 10000
    assert recorded[-1].usage.output_tokens == 100
    assert recorded[-1].usage.total_tokens == 30100


@pytest.mark.parametrize("status", ["cancelled", "canceled", "denied", "rejected"])
async def test_antigravity_acp_emits_error_result_for_cancelled_or_denied_tool_updates(
    tmp_path: Path, status: str,
) -> None:
    from kohaku.harness.antigravity_acp import _AntigravityACPProcess
    from kohaku.harness.backend import ExternalToolIntent, ExternalToolResult, ExternalTurnFinished

    class _FakeClient:
        async def initialize(self) -> None:
            return None

        async def session_new(self, *_args: object, **_kwargs: object) -> dict[str, object]:
            return {"sessionId": "sid-1"}

        async def set_config_option(self, *_args: object, **_kwargs: object) -> None:
            return None

        async def stream_prompt(self, _sid: str, _blocks: object):
            yield (
                "update",
                {
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "call-1",
                        "name": "write_file",
                        "args": {"Path": str(tmp_path / "qa_verdict.json")},
                    },
                },
            )
            yield (
                "update",
                {
                    "update": {
                        "sessionUpdate": "tool_call_update",
                        "toolCallId": "call-1",
                        "status": status,
                        "content": f"tool {status}",
                    },
                },
            )
            yield ("result", {"stopReason": "end_turn"})

        async def close(self) -> None:
            return None

    proc = _AntigravityACPProcess(
        cmd=["fake-agy"],
        bridge=None,
        workspace=tmp_path,
        extra_dirs=[],
        resume=None,
        fork_session=False,
    )
    proc._client = _FakeClient()  # type: ignore[assignment]
    req = _make_turn_request(tmp_path, policy=ExternalToolPolicy(write_scope=(tmp_path,)))
    events = [event async for event in proc.run(req, approve=None)]
    assert any(isinstance(e, ExternalToolIntent) and e.call.id == "call-1" for e in events)
    results = [e for e in events if isinstance(e, ExternalToolResult)]
    assert len(results) == 1
    assert results[0].call_id == "call-1"
    assert results[0].is_error is True
    assert results[0].dispatched is (status not in {"denied", "rejected"})
    assert results[0].content == f"tool {status}"
    assert isinstance(events[-1], ExternalTurnFinished)


async def _run_acp_scenario(
    workspace: Path, steps: list[dict[str, Any]], *, read_only: bool = False,
):
    server = workspace / "server"
    server.mkdir()
    wrapper = _write_fake_agy_script(server)
    (server / "fake_agy.py.scenario").write_text(json.dumps(steps))
    policy = ExternalToolPolicy(mode="full_access", write_scope=() if read_only else None)
    project = workspace / "src"
    project.mkdir()
    request = replace(
        _make_turn_request(project, policy=policy), private_roots=(workspace / "private",),
    )
    backend = AntigravityACPBackend(cli_path=str(wrapper))
    process = await backend.start(request, resume=None, fork_session=False)

    async def approve(*_args: Any):
        return "approve"

    try:
        events = [event async for event in process.run(request, approve)]
    finally:
        await process.close()
    replies = server / "fake_agy.py.replies"
    assert isinstance(events[-1], ExternalTurnFinished)
    return (
        replies.read_text().splitlines() if replies.exists() else [],
        [event for event in events if isinstance(event, ExternalToolResult)],
        events[-1].final_text,
    )


@pytest.mark.parametrize("target, read_only, selection", [
    ("src/file.py", False, "yes"),
    ("private/file.py", False, "no"),
    ("src/file.py", True, "no"),
])
async def test_acp_edit_permission_and_missing_result(
    tmp_path: Path, target: str, read_only: bool, selection: str,
):
    edit = {"toolCallId": "c1", "name": "edit_file", "args": {"Path": str(tmp_path / target)}}
    replies, results, _ = await _run_acp_scenario(tmp_path, [
        {"sessionUpdate": "tool_call", **edit},
        {"permission": edit},
        {"sessionUpdate": "tool_call", "toolCallId": "c2", "name": "write_file"},
    ], read_only=read_only)
    assert replies == [selection]
    if selection == "no":
        assert len(results) == 1
        assert results[0].call_id == "c1" and results[0].is_error and not results[0].dispatched
        assert "denied" in str(results[0].content) and "writable" in str(results[0].content)
    else:
        assert all(result.dispatched for result in results)


@pytest.mark.parametrize("status", ["denied", "rejected", "completed", "canceled", "cancelled"])
async def test_acp_inline_terminal_status_once(tmp_path: Path, status: str):
    terminal = {"toolCallId": "c1", "status": status, "content": "terminal output"}
    _, results, _ = await _run_acp_scenario(tmp_path, [
        {"sessionUpdate": "tool_call", "name": "edit_file", **terminal},
        {"sessionUpdate": "tool_call_update", **terminal},
    ])
    assert len(results) == 1
    assert results[0].call_id == "c1" and results[0].content == "terminal output"


@pytest.mark.parametrize("next_step, dispatched", [
    ("pending", False), ("in_progress", True), ("approved", True),
])
async def test_acp_cancel_before_or_after_start(tmp_path: Path, next_step: str, dispatched: bool):
    call = {"toolCallId": "c1", "name": "edit_file", "args": {"Path": str(tmp_path / "file.py")}}
    steps: list[dict[str, Any]] = [{"sessionUpdate": "tool_call", "status": "pending", **call}]
    if next_step == "approved":
        steps.append({"permission": call})
    elif next_step == "in_progress":
        steps.append({"sessionUpdate": "tool_call_update", "toolCallId": "c1", "status": next_step})
    steps.append({"sessionUpdate": "tool_call_update", "toolCallId": "c1", "status": "canceled"})
    _, results, _ = await _run_acp_scenario(tmp_path, steps)
    assert len(results) == 1 and results[0].dispatched is dispatched


@pytest.mark.parametrize("reply", ["", "I will use /workspace/src instead."])
async def test_acp_denial_final_text(tmp_path: Path, reply: str):
    edit = {"toolCallId": "c1", "name": "edit_file", "args": {"Path": str(tmp_path / "private/x")}}
    steps: list[dict[str, Any]] = [
        {"sessionUpdate": "tool_call", **edit},
        {"permission": edit},
    ]
    if reply:
        steps.append({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply}})
    _, _, final_text = await _run_acp_scenario(tmp_path, steps)
    if reply:
        assert final_text == reply
    else:
        assert final_text and "denied" in final_text and "writable" in final_text
