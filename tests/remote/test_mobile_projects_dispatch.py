"""Race the edge replay cache against a Desktop owner on one real step."""

import asyncio
import json
from pathlib import Path
from typing import Any

from kohaku.projects import ProjectsMutationService
from kohaku.session.routed_queue import DestinationRoutedQueue
from tests.projects.dispatch_support import KEY, dispatcher, link, request, seed
from tests.remote.test_mobile_projects_mutations import ORIGIN, _envelope_dict, _setup_mobile_edge
from tests.webui.test_projects_mutations_http import _post_req, _setup_http


async def test_edge_race(tmp_path: Path) -> None:
    store, sessions, lease, _, _, _, http, token, _ = await _setup_http(tmp_path)
    try:
        queue = DestinationRoutedQueue(sessions.routed_backend)
        origin = await seed(queue.backend)
        await link(store, origin)
        service = dispatcher(store, queue, "next_turn")
        mutations = ProjectsMutationService(store, dispatcher=service)
        http.projects_mutations = mutations
        _, tokens, _, edge, mobile = _setup_mobile_edge(
            tmp_path, work_store=store, sessions=sessions, mutations=mutations
        )

        async def identity(owner: bool):
            pair = tokens.issue_device(
                "install-owner-m" if owner else "install-writer-m",
                ("chat.read", "chat.write", "owner") if owner else ("chat.read", "chat.write"),
                device_fingerprint=("a" if owner else "b") * 64,
                device_generation=1,
                origin=ORIGIN,
            )
            return await edge.validator.validate(pair.access_token)

        owner = await identity(True)
        writer = await identity(False)

        async def submit(
            op: str, payload: dict[str, Any], action: str = "confirm", *, authorized: bool = True
        ):
            actor = owner if authorized else writer
            envelope = _envelope_dict(
                request_id=op,
                installation_id=actor.installation_id,
                principal=actor.installation_id,
                action="projects.dispatch." + action,
                payload=payload,
            )
            envelope["id"] = envelope.pop("request_id")
            return await edge.handle_ws_frame(actor, 1, {"type": "mutation", "envelope": envelope})

        body = request(origin)
        assert (await submit("req_denied", body, authorized=False))["error"] == "owner_required"
        desktop, result = await asyncio.gather(
            http.dispatch(
                None,
                _post_req(
                    "/api/projects/dispatch/confirm", token, dict(body, operation_id="desktop")
                ),
            ),
            submit("req_mobile", body),
        )
        assert desktop
        if result["ok"]:
            assert result["response"]["operation_id"] == "req_mobile"
            assert (
                desktop.status_code == 409
                and json.loads(desktop.body)["error"] == "duplicate_step_claim"
            )
        else:
            assert desktop.status_code == 200
            assert result["status_code"] == 409 and result["error"] == "duplicate_step_claim"
        (row,) = queue.reconcile_session(KEY)
        withdrawal = {"project_id": "p", "action_id": row.action_id}
        assert (await submit("req_denied2", withdrawal, "withdraw", authorized=False))[
            "error"
        ] == "owner_required"
        response = await submit("req_withdraw", withdrawal, "withdraw")
        assert response["response"]["operation_id"] == "req_withdraw"
        assert response["response"]["status"] == "withdrawn"
        assert (await submit("req_withdraw", withdrawal, "withdraw"))["result"][
            "decision"
        ] == "replayed"
        assert (await submit("req_confirm2", body))["response"]["operation_id"] == "req_confirm2"
        assert (await submit("req_confirm2", body))["result"]["decision"] == "replayed"
        assert len(queue.reconcile_session(KEY)) == 2
        # Mobile reaches the same owner exit for an ambiguous delivery.
        second = next(r for r in queue.reconcile_session(KEY) if r.action_id != row.action_id)
        queue._transition(second, "unconfirmed", "delivery_interrupted")
        uncertain = {"project_id": "p", "action_id": second.action_id}
        acknowledged = dict(uncertain, acknowledge_uncertain=True)
        assert (await submit("req_ack_denied", acknowledged, "withdraw", authorized=False))[
            "error"
        ] == "owner_required"
        plain = await submit("req_plain", uncertain, "withdraw")
        assert plain["response"]["status"] == "unconfirmed"
        marked = await submit("req_ack", acknowledged, "withdraw")
        assert marked["response"]["status"] == "withdrawn"
        assert marked["response"]["delivery_label"] == "Marked not sent"
        assert (await submit("req_ack", acknowledged, "withdraw"))["result"][
            "decision"
        ] == "replayed"
        closed = queue.lookup_receipt(KEY, second.action_id)
        assert closed and closed.status == "withdrawn" and closed.hold_reason == "marked_not_sent"
        mobile.projects_mutations = None
        unavailable = await submit("req_unavailable", body)
        assert unavailable["status_code"] == 503 and unavailable["error"] == "projects_unavailable"
    finally:
        if lease.close:
            await lease.close()


async def test_standard_mobile_request_races_separate_store_and_queue(tmp_path: Path) -> None:
    from kohaku.projects import WorkStore
    from kohaku.remote.operations import mobile_frame_allowed
    from tests.webui.test_projects_mutations_http import _ws_connection

    store, sessions, lease, _, _, _, desktop, token, _ = await _setup_http(tmp_path)
    try:
        first_queue = DestinationRoutedQueue(sessions.routed_backend)
        origin = await seed(first_queue.backend)
        await link(store, origin)
        desktop_service = dispatcher(store, first_queue, "next_turn")
        desktop.projects_mutations = ProjectsMutationService(store, dispatcher=desktop_service)
        mobile_store = WorkStore(store.db_path, owner_store_id=store.owner_store_id)
        mobile_queue = DestinationRoutedQueue(sessions.routed_backend)
        mobile_service = dispatcher(mobile_store, mobile_queue, "next_turn")
        _, tokens, _, edge, mobile = _setup_mobile_edge(
            tmp_path, work_store=mobile_store, sessions=sessions,
            mutations=ProjectsMutationService(mobile_store, dispatcher=mobile_service),
        )
        owner_pair = tokens.issue_device(
            "mobile-standard", ("chat.read", "chat.write", "owner"),
            device_fingerprint="a" * 64, device_generation=1, origin=ORIGIN,
        )
        writer_pair = tokens.issue_device(
            "mobile-writer", ("chat.read", "chat.write"),
            device_fingerprint="b" * 64, device_generation=1, origin=ORIGIN,
        )
        owner = await edge.validator.validate(owner_pair.access_token)
        writer = await edge.validator.validate(writer_pair.access_token)
        async def revalidate(connection):
            current = await edge.validator.validate(connection.mobile_access_token)
            return current == connection.mobile_identity

        mobile.mobile_revalidator = revalidate

        def connection(identity):
            result = _ws_connection(mobile_identity=identity)
            result.mobile_access_token = owner_pair.access_token if identity == owner else writer_pair.access_token
            return result

        action = "projects.dispatch.confirm"
        frame = {"type": "webui_request", "action": action}
        assert mobile_frame_allowed(owner.scopes, frame)
        assert not mobile_frame_allowed(writer.scopes, frame)
        denied = await mobile.dispatch_webui_mutation(
            connection(writer), action, dict(request(origin), operation_id="denied"),
        )
        assert denied.status_code == 403
        # A terminal predecessor is released by the confirmation paths themselves.
        predecessor = await desktop_service.confirm_dispatch(operation_id="prior", **request(origin))
        first_queue.withdraw_action(KEY, predecessor["action_id"])
        responses = await asyncio.gather(
            desktop.dispatch(None, _post_req(
                "/api/projects/dispatch/confirm", token, dict(request(origin), operation_id="desktop"),
            )),
            mobile.dispatch_webui_mutation(
                connection(owner), action, dict(request(origin), operation_id="mobile"),
            ),
        )
        assert sorted(r.status_code for r in responses) == [200, 409]
        assert await store.run_read(lambda c: c.execute(
            "SELECT count(*) FROM dispatch_attempts WHERE claim_state='active'"
        ).fetchone()[0]) == 1
        assert len([r for r in first_queue.snapshot_records() if r.status == "queued"]) == 1
        assert await desktop_service.list_active_dispatches("p") == await mobile_service.list_active_dispatches("p")
        current = (await mobile_service.list_active_dispatches("p"))[0]
        denied_exit = await mobile.dispatch_webui_mutation(
            connection(writer), "projects.dispatch.withdraw",
            dict(operation_id="denied-exit", project_id="p", action_id=current["action_id"]),
        )
        assert denied_exit.status_code == 403
    finally:
        if lease.close:
            await lease.close()
