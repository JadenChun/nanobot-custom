"""Owner POST and webui_request share the same dispatch receipts."""

import json
from pathlib import Path

import pytest

from kohaku.projects import DispatchError, ProjectsMutationService
from kohaku.session.routed_queue import DestinationRoutedQueue
from tests.projects.dispatch_support import KEY, dispatcher, link, request, seed
from tests.webui.test_projects_mutations_http import _post_req, _setup_http, _ws_connection


async def test_dispatch_routes(tmp_path: Path) -> None:
    store, sessions, lease, _, invalidator, events, http, token, _ = await _setup_http(tmp_path)
    invalidator.start()
    try:
        queue = DestinationRoutedQueue(sessions.routed_backend)
        origin = await seed(queue.backend)
        await link(store, origin)
        service = dispatcher(store, queue, "next_turn")
        http.projects_mutations = ProjectsMutationService(store, dispatcher=service)
        path = "/api/projects/dispatch/confirm"
        body = request(origin)
        response = await http.dispatch(
            None, _post_req(path, token, body, extra_headers={"X-Operation-Id": "confirm"})
        )
        assert response and response.status_code == 200
        payload = json.loads(response.body)
        assert payload["operation_id"] == "confirm" and payload["status"] == "queued"
        conn = _ws_connection()
        action = "projects.dispatch.confirm"
        replay = await http.dispatch_webui_mutation(
            conn, action, dict(body, operation_id="confirm")
        )
        assert json.loads(replay.body) == {**payload, "replayed": True}
        conflict = await http.dispatch_webui_mutation(
            conn, action, dict(body, operation_id="confirm", instruction="other")
        )
        assert (
            conflict.status_code == 409 and json.loads(conflict.body)["error"] == "payload_conflict"
        )
        withdraw = dict(project_id="p", operation_id="withdraw", action_id=payload["action_id"])
        result = await http.dispatch_webui_mutation(conn, "projects.dispatch.withdraw", withdraw)
        assert json.loads(result.body)["status"] == "withdrawn"
        again = await http.dispatch(
            None, _post_req("/api/projects/dispatch/withdraw", token, withdraw)
        )
        assert again and json.loads(again.body)["replayed"]
        await invalidator.flush_now()
        assert "work" in events
        http.projects_mutations = ProjectsMutationService(store)
        unavailable = await http.dispatch_webui_mutation(
            conn, action, dict(body, operation_id="new")
        )
        assert unavailable.status_code == 503
    finally:
        invalidator.close()
        if lease.close:
            await lease.close()


@pytest.mark.parametrize(
    "code",
    [
        "duplicate_step_claim",
        "stale_required_input",
        "checkout_overlap_refused",
        "mode_disabled",
        "capacity_exceeded",
        "origin_mismatch",
        "worker_busy",
        "steer_unavailable",
        "model_binding_changed",
        "payload_conflict",
        "projects_unavailable",
    ],
)
async def test_error_contract(tmp_path: Path, code: str, monkeypatch: pytest.MonkeyPatch) -> None:
    store, sessions, lease, _, _, _, http, _, _ = await _setup_http(tmp_path)
    try:
        service = dispatcher(store, DestinationRoutedQueue(sessions.routed_backend), "start")
        http.projects_mutations = ProjectsMutationService(store, dispatcher=service)

        async def reject(**_: object) -> None:
            raise DispatchError(code)

        monkeypatch.setattr(service, "confirm_dispatch", reject)
        result = await http.dispatch_webui_mutation(
            _ws_connection(), "projects.dispatch.confirm", {"operation_id": "op"}
        )
        assert result.status_code == (503 if code == "projects_unavailable" else 409)
        assert json.loads(result.body) == {"error": code, "detail": code, "details": {}}
    finally:
        if lease.close:
            await lease.close()


async def test_owner_marks_unconfirmed_dispatch_not_sent(tmp_path: Path) -> None:
    store, sessions, lease, _, _, _, http, token, _ = await _setup_http(tmp_path)
    try:
        queue = DestinationRoutedQueue(sessions.routed_backend)
        origin = await seed(queue.backend)
        await link(store, origin)
        service = dispatcher(store, queue, "next_turn")
        http.projects_mutations = ProjectsMutationService(store, dispatcher=service)
        conn = _ws_connection()
        confirmed = await http.dispatch_webui_mutation(
            conn, "projects.dispatch.confirm", dict(request(origin), operation_id="confirm")
        )
        action_id = json.loads(confirmed.body)["action_id"]
        row = queue.lookup_receipt(KEY, action_id)
        assert row
        await service.record_destination(
            queue._transition(row, "unconfirmed", "delivery_interrupted")
        )
        path = "/api/projects/dispatch/withdraw"
        base = dict(project_id="p", action_id=action_id)
        invalid = await http.dispatch(
            None,
            _post_req(path, token, dict(base, operation_id="bad", acknowledge_uncertain="yes")),
        )
        assert invalid and invalid.status_code == 400
        plain = await http.dispatch(None, _post_req(path, token, dict(base, operation_id="plain")))
        assert plain and json.loads(plain.body)["status"] == "unconfirmed"
        body = dict(base, operation_id="ack", acknowledge_uncertain=True)
        marked = await http.dispatch(None, _post_req(path, token, body))
        assert marked and marked.status_code == 200
        payload = json.loads(marked.body)
        assert payload["status"] == "withdrawn" and payload["delivery_label"] == "Marked not sent"
        replay = await http.dispatch_webui_mutation(conn, "projects.dispatch.withdraw", body)
        assert json.loads(replay.body) == {**payload, "replayed": True}
        conflict = await http.dispatch_webui_mutation(
            conn, "projects.dispatch.withdraw", dict(body, acknowledge_uncertain=False)
        )
        assert json.loads(conflict.body)["error"] == "payload_conflict"
        receipt = queue.lookup_receipt(KEY, action_id)
        assert receipt and receipt.status == "withdrawn"
        assert receipt.hold_reason == "marked_not_sent"
    finally:
        if lease.close:
            await lease.close()
