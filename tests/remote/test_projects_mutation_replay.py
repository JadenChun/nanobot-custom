"""Projects effects retain their exact delivery response through edge replay."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from kohaku.remote.protocol import MutationMode
from kohaku.remote.replay import MAX_REPLAY_RESULT_BYTES, OperationReplayCache
from tests.remote.test_mobile_projects_mutations import ORIGIN, _envelope_dict, _setup_mobile_edge
from tests.remote.test_replay import envelope
from tests.webui.test_projects_mutations_http import _setup_http


@pytest.mark.parametrize("status", [200, 400, 409])
async def test_projects_edge_replay_retains_success_and_failure_response(
    tmp_path: Path, status: int,
) -> None:
    store, sessions, lease, _, _, _, _, _, _ = await _setup_http(tmp_path)
    _, tokens, _, edge, _ = _setup_mobile_edge(
        tmp_path, work_store=store, sessions=sessions, mutations=None,
    )
    pair = tokens.issue_device(
        "install-owner-m", ("chat.read", "chat.write", "owner"),
        device_fingerprint="a" * 64, device_generation=1, origin=ORIGIN,
    )
    identity = await edge.validator.validate(pair.access_token)
    effect_response: dict[str, Any] = (
        {"status_code": status, "project": {"id": "p", "name": "Created"}, "operation_id": "req_replay"}
        if status == 200 else {
            "status_code": status, "error": "revision_conflict" if status == 409 else "invalid_request",
            "detail": "Review the current project.",
            "details": {"expected_revision": 2, "actual_revision": 3},
        }
    )
    effect = AsyncMock(return_value=effect_response)
    edge.mutation_handler = effect
    raw = _envelope_dict(
        request_id="req_replay", installation_id=identity.installation_id,
        principal=identity.installation_id, action="projects.project.create", payload={"name": "Created"},
    )
    try:
        first = await edge.handle_ws_frame(identity, 1, {"type": "mutation", "envelope": raw})
        assert first["ok"] is (status < 400)
        assert first["result"]["decision"] == "applied"
        assert "effect_response" not in first["result"]
        if status < 400:
            assert first["response"] == effect_response
        else:
            for key in ("status_code", "error", "detail", "details"):
                assert first[key] == effect_response[key]
        for mode in (MutationMode.SUBMIT, MutationMode.REPLAY_ONLY):
            replay = await edge.handle_ws_frame(
                identity, 1, {"type": "mutation", "envelope": {**raw, "mode": mode.value}},
            )
            assert replay["result"]["decision"] == "replayed"
            # Replay metadata changes as required by the existing protocol. Every
            # delivery field, including response presence/absence, remains exact.
            assert {**replay, "result": first["result"]} == first
        effect.assert_awaited_once()
    finally:
        if lease.close:
            await lease.close()


@pytest.mark.parametrize("oversized", [False, True])
async def test_replay_result_byte_limit_and_snapshot_isolation(oversized: bool) -> None:
    cache = OperationReplayCache()
    # Include multi-byte text to ensure the cap measures serialized UTF-8 bytes.
    response: dict[str, Any] = {"status_code": 200, "nested": {"text": "é"}}
    overhead = len(json.dumps(response, ensure_ascii=False).encode("utf-8")) - 2
    response["nested"]["text"] = "é" + "x" * (MAX_REPLAY_RESULT_BYTES - overhead - 2 + int(oversized))
    assert len(json.dumps(response, ensure_ascii=False).encode("utf-8")) == MAX_REPLAY_RESULT_BYTES + int(oversized)
    effect = AsyncMock(return_value=response)
    arguments = dict(
        current_generation=2, current_epoch=7,
        authorize=AsyncMock(return_value=True), effect=effect,
    )
    first = await cache.execute(envelope(), **arguments)
    assert first.effect_response is not None
    expected = json.loads(json.dumps(first.effect_response))
    if oversized:
        assert expected["error"] == "response_too_large"
        assert expected["status_code"] == 502
        assert expected["details"] == {"max_bytes": MAX_REPLAY_RESULT_BYTES}
    else:
        assert expected == response
    # Neither handler-owned objects nor a delivered outcome may mutate the cache.
    response["nested"]["text"] = "changed by handler"
    first.effect_response.clear()
    second = await cache.execute(envelope(mode="replay_only"), **arguments)
    assert second.effect_response == expected
    assert len(json.dumps(second.effect_response, ensure_ascii=False).encode("utf-8")) <= MAX_REPLAY_RESULT_BYTES
    effect.assert_awaited_once()
    assert set(second.model_dump(mode="json")) == {
        "decision", "request_id", "effect_id", "effect_count", "http_status",
    }


async def test_concurrent_replay_retains_one_effect_and_authorization_hides_response() -> None:
    cache = OperationReplayCache()
    ready = asyncio.Event()
    release = asyncio.Event()

    async def apply(_envelope) -> dict[str, Any]:
        ready.set()
        await release.wait()
        return {"status_code": 409, "error": "revision_conflict", "details": {"revision": 2}}

    effect = AsyncMock(side_effect=apply)
    arguments = dict(
        current_generation=2, current_epoch=7,
        authorize=AsyncMock(return_value=True), effect=effect,
    )
    task = asyncio.create_task(cache.execute(envelope(), **arguments))
    await ready.wait()
    joining = asyncio.create_task(cache.execute(envelope(), **arguments))
    release.set()
    first, replay = await asyncio.gather(task, joining)
    assert first.effect_response == replay.effect_response
    effect.assert_awaited_once()
    denied = await cache.execute(
        envelope(mode="replay_only"),
        **{**arguments, "authorize": AsyncMock(return_value=False)},
    )
    assert denied.http_status == 403 and denied.effect_response is None
    conflict = await cache.execute(
        envelope(mode="replay_only", principal="other-device"), **arguments,
    )
    assert conflict.http_status == 409 and conflict.effect_response is None
