"""Projects request limits apply before parsing and across both transports."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from kohaku.projects import request_limits
from kohaku.projects.creation import ProjectCreation
from kohaku.remote.operations import OperationRegistryError, load_registry
from kohaku.session.routed_queue import DestinationRoutedQueue
from kohaku.webui.inbound_commands import WebUICommandRouter
from kohaku.webui.ws_http import _PROJECTS_MUTATION_ACTION_PATHS, GatewayHTTPHandler
from tests.projects.dispatch_support import dispatcher, request
from tests.webui.test_mutation_outcomes import _bare_router
from tests.webui.test_projects_mutations_http import _post_req, _setup_http, _ws_connection

# Explicit expectations prevent a newly added route from silently escaping coverage.
ROUTES = {
    "projects.project.create": "/api/projects/create",
    "projects.outcome.create": "/api/projects/outcomes/create",
    "projects.outcome.update": "/api/projects/outcomes/update",
    "projects.assignment.attach": "/api/projects/assignments/attach",
    "projects.assignment.end": "/api/projects/assignments/end",
    "projects.assignment.archive": "/api/projects/assignments/archive",
    "projects.assignment.reconnect": "/api/projects/assignments/reconnect",
    "projects.question.resolve": "/api/projects/questions/resolve",
    "projects.decision.correct": "/api/projects/decisions/correct",
    "projects.artifact.share": "/api/projects/artifacts/share",
    "projects.artifact.revoke": "/api/projects/artifacts/revoke",
    "projects.project.purge": "/api/projects/purge",
    "projects.creation.preview": "/api/projects/creation/preview",
    "projects.creation.confirm": "/api/projects/creation/confirm",
    "projects.creation.reconcile": "/api/projects/creation/reconcile",
    "projects.dispatch.confirm": "/api/projects/dispatch/confirm",
    "projects.dispatch.withdraw": "/api/projects/dispatch/withdraw",
    "projects.launch.abandon": "/api/projects/launch/abandon",
    "projects.worktree.discard": "/api/projects/worktree/discard",
    "projects.worktree.remove": "/api/projects/worktree/remove",
}


async def test_every_projects_http_route_uses_its_registered_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert ROUTES == _PROJECTS_MUTATION_ACTION_PATHS
    _, _, lease, _, _, _, http, token, _ = await _setup_http(tmp_path)
    registry = load_registry()
    # Distinct limits prove each route passes its own action to the shared helper.
    specs = {
        action: replace(registry.mutations[action], max_request_bytes=100 + index)
        for index, action in enumerate(ROUTES)
    }
    monkeypatch.setattr(request_limits, "load_registry", lambda: replace(registry, mutations=specs))
    try:
        for action, path in ROUTES.items():
            maximum = specs[action].max_request_bytes
            assert maximum is not None
            req = _post_req(path, token, {})
            req.body = b"!" * (maximum + 1)
            response = await http.dispatch(None, req)
            assert response is not None and response.status_code == 413, action
            body = json.loads(response.body)
            assert body["error"] == "request_too_large", action
            assert body["details"] == {"max_bytes": maximum}, action
            assert "no-store" in response.headers["Cache-Control"]
            req.body = b"!" * maximum
            response = await http.dispatch(None, req)
            assert response is not None and response.status_code == 400, action
            assert json.loads(response.body)["detail"] == "Malformed JSON body.", action
    finally:
        if lease.close:
            await lease.close()


def test_oversized_http_body_is_rejected_without_json_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_parse(*_args: Any, **_kwargs: Any) -> Any:
        pytest.fail("Oversized body reached JSON parsing")

    req = _post_req("/api/projects/create", "unused", {})
    # Non-ASCII input ensures we measure bytes, not decoded character count.
    req.body = ("é" * 32_769).encode("utf-8")
    load_registry()  # Warm the registry before replacing the shared json.loads function.
    monkeypatch.setattr(json, "loads", fail_parse)
    payload, error = GatewayHTTPHandler._parse_projects_mutation_payload(req, "projects.project.create")
    assert payload is None and error is not None
    assert error[0] == 413 and error[1]["error"] == "request_too_large"


@pytest.mark.parametrize("fallback", ["missing", "unlimited", "unavailable"])
async def test_projects_http_fallback_limit_and_exact_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fallback: str,
) -> None:
    _, _, lease, _, _, _, http, token, _ = await _setup_http(tmp_path)
    registry = load_registry()
    action = "projects.project.create"
    specs = {} if fallback == "missing" else {
        action: replace(registry.mutations[action], max_request_bytes=None),
    }

    def registry_lookup():
        if fallback == "unavailable":
            raise OperationRegistryError("unavailable")
        return replace(registry, mutations=specs)

    monkeypatch.setattr(request_limits, "load_registry", registry_lookup)
    try:
        req = _post_req(ROUTES[action], token, {"operation_id": "boundary", "name": "Accepted"})
        req.body += b" " * (65_536 - len(req.body))
        response = await http.dispatch(None, req)
        assert response is not None and response.status_code == 200
        assert json.loads(response.body)["project"]["name"] == "Accepted"
        req.body += b" "
        response = await http.dispatch(None, req)
        assert response is not None and response.status_code == 413
        assert json.loads(response.body)["details"] == {"max_bytes": 65_536}
    finally:
        if lease.close:
            await lease.close()


async def test_socket_limit_uses_shared_helper_and_keeps_error_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    action = "projects.project.create"
    registry = load_registry()
    payload = {"name": "é"}
    size = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    spec = replace(registry.mutations[action], max_request_bytes=size - 1)
    # Only the helper's registry view changes, proving the socket consults it.
    monkeypatch.setattr(
        request_limits, "load_registry", lambda: replace(registry, mutations={action: spec}),
    )
    dispatch = AsyncMock(return_value=SimpleNamespace(status_code=200, body=b"{}"))
    router: WebUICommandRouter = _bare_router(dispatch)
    response = await router.execute_webui_request(object(), action, payload)
    assert response.status == 413
    assert response.message == "request_too_large"
    assert response.outcome == "not_applied"
    dispatch.assert_not_awaited()
    monkeypatch.setattr(
        request_limits, "load_registry",
        lambda: replace(registry, mutations={action: replace(spec, max_request_bytes=size)}),
    )
    response = await router.execute_webui_request(object(), action, payload)
    assert response.status is None and response.outcome == "applied"
    dispatch.assert_awaited_once()


async def test_creation_dispatch_and_legacy_field_limits_return_invalid_request(tmp_path: Path) -> None:
    store, sessions, lease, _, _, _, http, token, workspace = await _setup_http(tmp_path)
    # Real request validators reject these before any creation runtime is consulted.
    assert http.projects_mutations is not None
    http.projects_mutations.creation = object.__new__(ProjectCreation)
    http.projects_mutations.dispatcher = dispatcher(
        store, DestinationRoutedQueue(sessions.routed_backend), "next_turn",
    )
    from kohaku.projects.models import SourceOrigin

    origin = SourceOrigin(store_identity="store", session_key="websocket:worker", incarnation="inc", generation=1)
    dispatch_payload = dict(request(origin), operation_id="dispatch")
    draft = dict(operation_id="draft", project_id="p", kind="session", workspace=str(workspace))
    confirmation = dict(operation_id="confirm", project_id="p", preview_id="draft", digest="digest")
    cases: list[tuple[str, dict[str, Any], str, Any]] = []
    for field in (
        "operation_id", "project_id", "outcome_id", "step_id", "assignment_id",
        "target_run_id", "target_turn_id", "predecessor_turn_id",
    ):
        cases.append(("projects.dispatch.confirm", dispatch_payload, field, "x" * 129))
    cases.extend([
        ("projects.dispatch.confirm", dispatch_payload, "instruction", "x" * 16_385),
        ("projects.dispatch.confirm", dispatch_payload, "required_inputs", {str(i): 1 for i in range(65)}),
        ("projects.dispatch.confirm", dispatch_payload, "required_inputs", {"x" * 129: 1}),
    ])
    for field, maximum in {
        "operation_id": 128, "project_id": 128, "workspace": 4096,
        "branch": 64, "checkout_id": 128, "role": 512, "title": 512,
        "preset": 128, "effort": 128, "outcome_id": 128,
    }.items():
        cases.append(("projects.creation.preview", draft, field, "x" * (maximum + 1)))
    for field, maximum in request_limits.ORIGIN_FIELD_LIMITS:
        large_origin = {**origin.model_dump(), field: "x" * (maximum + 1)}
        cases.append(("projects.dispatch.confirm", dispatch_payload, "expected_origin", large_origin))
        cases.append(("projects.creation.preview", draft, "predecessor", {
            "assignment_id": "a", "revision": 1, "origin": large_origin,
        }))
    binding = dict(
        preset="default", provider="openai", model="gpt-4.1", locality="cloud",
        config_fingerprint="fingerprint", scope="this_action", locality_disclosure="confirmed",
    )
    for field, maximum in {
        "preset": 128, "provider": 128, "model": 512, "reasoning_effort": 128,
        "config_fingerprint": 128, "locality_disclosure": 4096,
    }.items():
        cases.append(("projects.dispatch.confirm", dispatch_payload, "model_binding", {
            **binding, field: "x" * (maximum + 1),
        }))
    for action in (
        "projects.creation.confirm", "projects.creation.reconcile",
        "projects.launch.abandon", "projects.worktree.discard", "projects.worktree.remove",
    ):
        for field in confirmation:
            cases.append((action, confirmation, field, "x" * 129))
    for action, base, field, value in [
        ("projects.project.create", {"name": "Project"}, "name", "x" * 513),
        ("projects.project.create", {"name": "Project"}, "purpose", "x" * 16_385),
        ("projects.project.create", {"name": "Project"}, "workspace_refs", ["x"] * 65),
        ("projects.project.create", {"name": "Project"}, "workspace_refs", ["x" * 4097]),
        ("projects.outcome.create", {"project_id": "p"}, "objective", "x" * 4097),
        ("projects.outcome.create", {"project_id": "p", "objective": "Goal"}, "criteria", "x" * 16_385),
        ("projects.outcome.update", {"project_id": "p", "outcome_id": "o", "expected_revision": 1}, "next_action", "x" * 4097),
        ("projects.assignment.attach", {"project_id": "p", "role": "Worker"}, "session_key", "x" * (request_limits.MAX_SESSION_KEY_CHARS + 1)),
        ("projects.assignment.attach", {"project_id": "p", "session_key": "websocket:worker"}, "role", "x" * 513),
        ("projects.question.resolve", {"project_id": "p", "question_entry_id": "q", "expected_revision": 1}, "answer_value", "x" * 16_385),
        ("projects.decision.correct", {"project_id": "p", "decision_entry_id": "d", "expected_revision": 1}, "new_value", "x" * 16_385),
        ("projects.artifact.revoke", {"project_id": "p", "artifact_id": "a"}, "reason", "x" * 16_385),
        ("projects.artifact.share", {"project_id": "p", "target_assignment_id": "a", "source_session_key": "websocket:worker"}, "source_path", "x" * 4097),
        ("projects.artifact.share", {"project_id": "p", "target_assignment_id": "a", "source_session_key": "websocket:worker", "source_path": "file"}, "label", "x" * 513),
    ]:
        cases.append((action, dict(operation_id="legacy", **base), field, value))
    try:
        for action, base, field, value in cases:
            payload = {**base, field: value}
            for transport in ("http", "socket"):
                if transport == "http":
                    response = await http.dispatch(None, _post_req(ROUTES[action], token, payload))
                else:
                    response = await http.dispatch_webui_mutation(_ws_connection(), action, payload)
                assert response is not None and response.status_code == 400, (action, field, transport)
                body = json.loads(response.body)
                assert body["error"] == "invalid_request", (action, field, transport, body)
                assert field in body["detail"], (action, field, transport, body)
        for action, key, base in (
            ("projects.assignment.attach", "expected_origin", dict(
                project_id="p", role="Reader", session_key="websocket:worker",
            )),
            ("projects.assignment.reconnect", "new_origin", dict(
                project_id="p", assignment_id="a", expected_revision=1,
            )),
        ):
            for field, maximum in request_limits.ORIGIN_FIELD_LIMITS:
                payload = dict(operation_id="origin", **base, **{
                    key: {**origin.model_dump(), field: "x" * (maximum + 1)},
                })
                response = await http.dispatch(None, _post_req(ROUTES[action], token, payload))
                assert response is not None and response.status_code == 400
                body = json.loads(response.body)
                assert body["error"] == "invalid_request" and field in body["detail"]
    finally:
        if lease.close:
            await lease.close()


def test_origin_limits_allow_long_channel_session_keys() -> None:
    # Channel conversation ids (e.g. Teams threads) can exceed 128 characters.
    long_key = "msteams:" + "c" * 300
    origin = {"store_identity": "s" * 128, "session_key": long_key, "incarnation": "i" * 128}
    assert request_limits.origin_field_error(origin, label="expected_origin") is None
    assert request_limits.origin_field_error(
        {**origin, "session_key": "k" * (request_limits.MAX_SESSION_KEY_CHARS + 1)},
        label="expected_origin",
    ) == f"expected_origin.session_key allows at most {request_limits.MAX_SESSION_KEY_CHARS} characters"
    assert request_limits.origin_field_error(
        {**origin, "incarnation": "i" * 129}, label="predecessor.origin"
    ) == "predecessor.origin.incarnation allows at most 128 characters"


def test_direct_input_resolution_bounds_observed_event_ids() -> None:
    from pydantic import ValidationError

    from kohaku.projects.mutations import DirectInputResolution

    base = {"disposition": "confirm_meaning", "observed_source_revision": 1}
    DirectInputResolution.model_validate({**base, "observed_event_ids": ["e" * 128] * 64})
    with pytest.raises(ValidationError):
        DirectInputResolution.model_validate({**base, "observed_event_ids": ["e"] * 65})
    with pytest.raises(ValidationError):
        DirectInputResolution.model_validate({**base, "observed_event_ids": ["e" * 129]})
