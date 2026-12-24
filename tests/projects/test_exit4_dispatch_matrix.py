"""Exit 4: stop the process at each cross-store boundary and reopen both files."""

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from kohaku.projects import (
    DispatchCapabilities,
    DispatchError,
    ProjectsMutationService,
    ProjectsReadProjection,
    WorkStore,
)
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.routed_queue import DestinationRoutedQueue, RoutedInputRecord
from tests.projects.dispatch_support import KEY, backend, dispatcher, link, request, seed

MODES = ("start", "steer", "next_turn")


async def interrupt(root: Path, mode: str, point: str) -> None:
    destination = backend(root)
    origin = await seed(destination)
    store = WorkStore(root / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)

    def crash(stage: str) -> None:
        if stage == point:
            os._exit(88)

    def consume(row: RoutedInputRecord) -> None:
        crash("authorization")
        delivery = row.followup_id or row.admitted_turn_id
        assert delivery
        with (root / "effects").open("a") as f:
            f.write(delivery + "\n")
        crash("source_commit")
        queue.confirm_consumed(KEY, row.action_id, delivery_id=delivery)
        crash("consumption")

    async def deliver(row: RoutedInputRecord) -> bool:
        consume(row)
        return True

    queue = DestinationRoutedQueue(
        destination,
        active_steer=lambda _: ("run", "turn"),
        deliver_steer=deliver,
        wake_turn=consume,
    )
    service = dispatcher(store, queue, mode)
    original = store.run_write

    async def write(*args: Any, **kwargs: Any) -> Any:
        result = await original(*args, **kwargs)
        rows = await store.run_read(lambda c: c.execute(
            "SELECT status,authorization_possible FROM dispatch_attempts"
        ).fetchall())
        if rows and rows[0][0] == "pending_claim":
            crash("reservation")
        if rows and rows[0][0] == "claimed" and not rows[0][1]:
            crash("claim")
        if rows and rows[0][1]:
            crash("source_grant")
        return result

    setattr(store, "run_write", write)
    enqueue = queue.enqueue_next_turn

    def enqueue_crash(**kwargs: Any):
        row = enqueue(**kwargs)
        crash("queue")
        return row

    setattr(queue, "enqueue_next_turn", enqueue_crash)
    authorize = service.pre_release_gate

    async def gate(row: RoutedInputRecord):
        crash("queue")
        return await authorize(row)

    setattr(service, "pre_release_gate", gate)
    args = request(origin, mode)
    if mode == "steer":
        async with acquire_execution(destination, KEY, run_id="run"):
            await service.confirm_dispatch(operation_id="op", **args)
    else:
        await service.confirm_dispatch(operation_id="op", **args)
        if mode == "next_turn":
            await queue.release_next_eligible(
                KEY, settled_predecessor="turn_4", pre_release_gate=gate
            )
    raise AssertionError("crash boundary not reached")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("point", ("reservation", "claim", "queue", "source_grant", "authorization", "source_commit", "consumption"))
async def test_restart(tmp_path: Path, mode: str, point: str) -> None:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "tests.projects.test_exit4_dispatch_matrix",
        str(tmp_path),
        mode,
        point,
    )
    assert await process.wait() == 88
    from unittest.mock import Mock

    from kohaku.agent.loop import AgentLoop
    from kohaku.agent.tools.exec_session import ExecSessionManager
    from kohaku.config.schema import Config
    from kohaku.projects import ProjectsInvalidationCoordinator
    from kohaku.projects.gateway_dispatch import GatewayDispatch

    destination = backend(tmp_path)
    snapshot = destination.source.load_source_snapshot(KEY)
    assert "direct input" in str(snapshot.events)
    store = WorkStore(tmp_path / "work.db", owner_store_id=snapshot.state.store_identity)
    agent = Mock(spec=AgentLoop)
    agent.sessions = Mock(routed_backend=destination)
    runtime = GatewayDispatch(
        store, agent, Config(), ExecSessionManager(), Mock(spec=ProjectsInvalidationCoordinator)
    )
    await runtime.start()
    assert not runtime.tasks
    await runtime.close()
    queue = runtime.queue
    service = runtime.dispatcher
    await service.reconcile_all_pending()
    ((action, status),) = await store.run_read(
        lambda c: c.execute("SELECT action_id,status FROM dispatch_attempts").fetchall()
    )
    assert status == {"reservation": "held", "claim": "rejected"}.get(point, "claimed")
    from kohaku.projects import SourceOrigin

    projected = await service.confirm_dispatch(
        operation_id="op", **request(SourceOrigin.from_origin(snapshot.state), mode)
    )
    assert projected["status"] == {
        "reservation": "held", "claim": "rejected", "queue": "held", "source_grant": "held",
        "authorization": "unconfirmed", "source_commit": "unconfirmed", "consumption": "consumed",
    }[point]
    active = await service.list_active_dispatches("p")
    assert [row["action_id"] for row in active] == ([] if status == "rejected" else [action])
    result = await service.confirm_dispatch(
        operation_id="op", **request(SourceOrigin.from_origin(snapshot.state), mode)
    )
    assert result["replayed"] and result["action_id"] == action
    item = result
    if point == "claim" and mode == "next_turn":
        fresh = await dispatcher(store, queue, mode).confirm_dispatch(
            operation_id="fresh", **request(SourceOrigin.from_origin(snapshot.state), mode)
        )
        assert fresh["status"] == "queued" and fresh["action_id"] != action
        assert queue.withdraw_action(KEY, fresh["action_id"]).status == "withdrawn"
    assert (
        await queue.release_next_eligible(
            KEY, settled_predecessor="turn_4", pre_release_gate=service.pre_release_gate
        )
        is None
    )
    effects = tmp_path / "effects"
    if point in ("source_commit", "consumption"):
        assert effects.read_text().splitlines() == [
            item["receipt"]["followup_id" if mode == "steer" else "admitted_turn_id"]
        ]
    else:
        assert not effects.exists()


@pytest.mark.parametrize("mode", MODES)
async def test_independent_switches(tmp_path: Path, mode: str) -> None:
    queue = DestinationRoutedQueue(backend(tmp_path))
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    service = dispatcher(store, queue, mode)
    for disabled in set(MODES) - {mode}:
        with pytest.raises(DispatchError, match="mode_disabled"):
            await service.confirm_dispatch(operation_id=disabled, **request(origin, disabled))
    assert not queue.reconcile_session(KEY)
    assert DispatchCapabilities() == DispatchCapabilities(False, False, False)


async def test_detail_lists_the_dispatch_on_its_session(tmp_path: Path) -> None:
    queue = DestinationRoutedQueue(backend(tmp_path))
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    service = dispatcher(store, queue, "next_turn")
    await service.confirm_dispatch(operation_id="op", **request(origin))
    assert await queue.release_next_eligible(
        KEY, settled_predecessor="turn_4", pre_release_gate=service.pre_release_gate
    )
    detail = await ProjectsReadProjection(store, dispatcher=service).detail("p")
    assert detail and detail.dispatch_capabilities and detail.dispatch_capabilities.next_turn
    (item,) = detail.active_dispatches
    (assignment,) = detail.project.project_sessions
    assert assignment.active_dispatches == [item]
    assert assignment.dispatch_capabilities == detail.dispatch_capabilities
    assert item.status == "authorized"


@pytest.mark.parametrize("reason", ("stop", "reset", "replacement", "direct"))
async def test_unclean(tmp_path: Path, reason: str) -> None:
    queue = DestinationRoutedQueue(backend(tmp_path))
    origin = await seed(queue.backend)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    await link(store, origin)
    service = dispatcher(store, queue, "next_turn")
    await service.confirm_dispatch(operation_id="op", **request(origin))
    if reason == "reset":
        async with acquire_execution(queue.backend, KEY, run_id="reset") as owner:
            await owner.quiesce()
            queue.backend.source.reset_source_session(
                KEY, owner.read_snapshot().state, [], owner=owner
            )
    row = await queue.release_next_eligible(
        KEY,
        settled_predecessor="other" if reason == "replacement" else "turn_4",
        stopped=reason == "stop",
        direct_input_intervened=reason == "direct",
        pre_release_gate=service.pre_release_gate,
    )
    assert row and row.status == "held" and not row.admitted_turn_id
    await service.reconcile_all_pending()
    assert (await service.list_active_dispatches("p"))[0]["status"] == "held"


@pytest.mark.parametrize("mode, shared", [
    *((mode, None) for mode in MODES),
    *(("home", case) for case in ("start", "send", "manage", "link", "delete", "auto")),
    *(("fresh", case) for case in (None, "idle", "archived", "override", "retry", "unknown")),
])
async def test_live_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, shared: str | None,
) -> None:
    from kohaku.agent.tools.exec_session import ExecSessionManager
    from kohaku.agent.turn import TurnRequest, TurnSource
    from kohaku.bus.events import InboundMessage
    from kohaku.config.schema import Config, ModelPresetConfig
    from kohaku.projects import (
        ProjectsInvalidationCoordinator,
        SourceOrigin,
        resolve_routing_choice,
    )
    from kohaku.projects.gateway_dispatch import GatewayDispatch
    from kohaku.providers.base import LLMProvider, LLMResponse
    from kohaku.providers.factory import ProviderSnapshot
    from kohaku.runtime_composition import RuntimeComposition
    from kohaku.session.next_turn_preferences import read_preferences

    entered, resume = asyncio.Event(), asyncio.Event()
    models: list[str | None] = []

    class Provider(LLMProvider):
        async def chat(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            model: str | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            models.append(model)
            if len(models) == 2:
                entered.set()
                await asyncio.wait_for(resume.wait(), 8)
            return LLMResponse(content=f"from {model}", finish_reason="stop")

        def get_default_model(self) -> str:
            return "openai/gpt-4.1"

    provider = Provider(provider_name="openai")
    monkeypatch.setattr("kohaku.providers.factory.make_provider", lambda config: provider)
    config = Config()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config.agents.defaults.workspace = str(workspace)
    if mode == "home":
        config.tools.restrict_to_workspace = True
    config.model_presets = {
        name: ModelPresetConfig(provider="openai", model=model, context_window_tokens=128000)
        for name, model in [("once", "openai/gpt-4.1"), ("direct", "openai/o3")]
    }
    composition = RuntimeComposition.define(config, sessions_root=tmp_path / "sessions")
    handle = await composition.acquire()
    loop = handle.agent
    # The gateway enables Projects observation with superagent.enabled.
    loop.projects_observation_enabled = True

    def load(name: str) -> ProviderSnapshot:
        return ProviderSnapshot(
            provider=provider,
            model=config.model_presets[name].model,
            context_window_tokens=128000,
            signature=(name,),
        )

    monkeypatch.setattr(loop.runtime_resolver, "_preset_snapshot_loader", load)
    loop.set_session_model_preset(KEY, "once")

    def turn(name: str) -> TurnRequest:
        return TurnRequest(
            content=name,
            session_key=KEY,
            source=TurnSource.GATEWAY,
            metadata={"webui": True, "webui_turn_id": name},
        )

    await loop.execute_turn(turn("initial"))
    dest = handle.sessions.routed_backend
    origin = SourceOrigin.from_origin(dest.source.load_source_snapshot(KEY).state)
    store = WorkStore(tmp_path / "work.db", owner_store_id=origin.store_identity)
    if mode == "fresh":
        await store.create_project(name="Project", project_id="p")
        if shared:
            sibling = await store.link_session(
                project_id="p", role="Editing",
                origin=origin if shared != "unknown" else origin.model_copy(
                    update={"session_key": "websocket:missing"}
                ),
            )
            if shared == "archived":
                await ProjectsMutationService(store).archive_assignment(
                    operation_id="archive", project_id="p", assignment_id=sibling.id,
                    archived=True, expected_revision=sibling.revision,
                )
    elif mode != "home":
        await link(store, origin)
    runtime = GatewayDispatch(
        store,
        loop,
        config,
        ExecSessionManager(),
        ProjectsInvalidationCoordinator(bus=handle.bus, work_store=store),
    )
    await runtime.start()
    try:
        if mode == "home":
            from dataclasses import replace

            from kohaku.agent.tools.context import RequestContext, request_context
            from kohaku.agent.tools.session_messages import ListSessionsTool
            from kohaku.projects.assistant_tools import ManageChatsTool, WorkProposalPayload
            from kohaku.projects.creation import ProjectCreation
            from kohaku.webui import sidebar_state

            monkeypatch.setattr(sidebar_state, "webui_sidebar_state_path", lambda: tmp_path / "sidebar")
            resume.set()
            service = ProjectCreation(runtime, home_key=lambda: KEY)
            mutations = ProjectsMutationService(store, source_reader=loop.sessions, creation=service)
            config.superagent.dispatch.auto_approve_chats = shared in ("auto", "delete", "manage", "link")
            tool = ManageChatsTool(home_session_key=KEY, creation=service)
            message = "Don't include the tests. Keep the data intact."
            params: dict[str, Any] = {"message": message, "summary": "Review costs"}
            ctx = RequestContext(channel="websocket", chat_id="draft", session_key=KEY,
                                 source_state=dest.source.load_source_snapshot(KEY).state)
            if shared == "start":
                params.update(action="start", model="once", title="Review costs")
            else:
                target = "websocket:other"
                loop.set_session_model_preset(target, "once")
                await loop.execute_turn(replace(turn("other"), session_key=target))
                assert loop.sessions.update_session_metadata(target, {"webui": True}, fsync=True)
                with request_context(ctx):
                    await ListSessionsTool(loop.sessions).execute()
                name, = [k for k, v in ctx.listed_chats.items() if v.session_key == target]
                params.update(action="send", chat="@" + name)
                if shared == "manage":
                    params = dict(action="archive", chat=params["chat"])
                if shared == "auto":
                    assert runtime.approval.sandbox(SourceOrigin.from_origin(ctx.listed_chats[name]))
                if shared == "link":
                    from kohaku.projects.home_management_tool import ManageProjectsTool

                    await store.create_project(project_id="p", name="Research")
                    tool = ManageProjectsTool(mutations=mutations, home_session_key=KEY,
                                              projection=ProjectsReadProjection(store, source_reader=loop.sessions))
                    params = dict(action="link_session", project_id="p", chat=params["chat"])
                if shared == "delete":
                    from types import SimpleNamespace

                    from kohaku.webui import ws_http

                    handler = SimpleNamespace(session_manager=loop.sessions, cron_service=None,
                        local_trigger_store=None, workspaces=SimpleNamespace(discard_draft_scope=lambda _: False))
                    monkeypatch.setattr(ws_http, "delete_webui_transcript_result", lambda _: SimpleNamespace(
                        deleted=False, complete=True, remaining=[],
                    ))
                    service.delete_chat = lambda origin, rev: ws_http.GatewayHTTPHandler.delete_home_chat(
                        handler, origin, rev,
                    )
                    params = dict(action="delete", chat=params["chat"])

            async def approve() -> None:
                with request_context(replace(ctx)):
                    result = await tool.execute(**params)
                assert isinstance(result, str) and not getattr(result, "is_error", False), result
                card = WorkProposalPayload.model_validate_json(result)
                assert not card.blocked_reason and card.sending == (shared == "auto"), card
                if shared == "delete":
                    state = loop.sessions.read_saved_source_metadata(target).state
                    assert not loop.sessions.delete_session(target, expected_source=replace(state, revision=0))
                    assert not service.delete_chat(card.expected_origin, state.revision + 1)
                    with monkeypatch.context() as jobs:
                        jobs.setattr(ws_http, "session_automation_jobs", lambda *a, **kw: [object()])
                        assert not service.delete_chat(card.expected_origin, state.revision)
                    assert loop.sessions.read_saved_source_metadata(target).state == state
                if not card.sending:
                    overview = await ProjectsReadProjection(store, source_reader=loop.sessions).overview()
                    assert not overview.work_proposals[0].get("blocked_reason")
                    await asyncio.gather(*(service.decide(None, card.proposal_id, "accept") for _ in range(2)))
                async with asyncio.timeout(8):
                    while runtime.tasks:
                        await asyncio.gather(*runtime.tasks)
                        await asyncio.sleep(0)
                status = await store.run_read(lambda c: tuple(c.execute(
                    "SELECT state,reason FROM work_proposals WHERE id=?", (card.proposal_id,),
                ).fetchone()))
                assert status == ("accepted", None), status

            await approve()
            if shared == "delete":
                assert not loop.sessions.read_saved_source_metadata(target)
                return
            worker, = await store.list_assignments(active_only=True)
            if shared == "link":
                assert worker.project_id == "p"
                return
            assert worker.project_id is None
            if shared == "manage":
                assert worker.archived_at and target in sidebar_state.read_webui_sidebar_state()["archived_keys"]
                params["action"] = "restore"
                await approve()
                assert not (await store.get_assignment(worker.id)).archived_at
                assert target not in sidebar_state.read_webui_sidebar_state()["archived_keys"]
            else:
                snapshot = dest.source.load_source_snapshot(worker.origin.session_key)
                assert str(snapshot.events).count(message) == 1
            return
        args = request(origin, mode)
        choice = resolve_routing_choice(config, preset_name="once")
        if mode == "fresh":
            from kohaku.projects.assistant_tools import (
                ProposalModelChoice,
                ProposalWorkspaceScope,
                WorkProposalPayload,
            )
            from kohaku.projects.creation import ProjectCreation

            service = ProjectCreation(runtime)
            proposal = await service.offer(WorkProposalPayload(
                project_id="p", proposal_id="prop_fresh", mode="start_fresh",
                role="Review", destination_label="Review", instruction="Review costs",
                executable_in_inc3=False, fit_rationale="Independent review",
                model_choice=ProposalModelChoice.model_validate(choice, from_attributes=True),
                workspace_scope=ProposalWorkspaceScope(
                    folder_path=str(workspace), shared_context_summary="Project",
                ),
            ), origin)
            assert not proposal.blocked_reason
            resume.set()

            async def decide(action: str) -> None:
                await asyncio.gather(*(service.decide("p", "prop_fresh", action) for _ in range(2)))
                async with asyncio.timeout(8):
                    while runtime.tasks:
                        await asyncio.gather(*runtime.tasks)
                        await asyncio.sleep(0)

            if shared in ("override", "retry"):
                async with acquire_execution(dest, KEY, run_id="editing"):
                    await decide("accept")
                    assert len(await store.list_assignments(active_only=True)) == 1
                    overview = await ProjectsReadProjection(store, source_reader=loop.sessions).overview()
                    (card,) = overview.work_proposals
                    assert not card["blocked_reason"]
                    if shared == "override":
                        await decide("override:" + card["workspace_conflict"]["scope"])
                if shared == "retry":
                    await decide("retry")
            else:
                await decide("accept")
            if shared == "unknown":
                assert len(await store.list_assignments(active_only=True)) == 1
                return
            links = await store.list_assignments(project_id="p", active_only=True)
            (worker,) = [a for a in links if a.role == "Review"]
            snapshot = dest.source.load_source_snapshot(worker.origin.session_key)
            assert str(snapshot.events).count("Review costs") == 1
            return
        args["model_binding"] = choice.model_dump(
            include={
                "preset",
                "model",
                "provider",
                "locality",
                "config_fingerprint",
                "reasoning_effort",
            }
        )
        predecessor = None
        if mode != "start":
            msg = InboundMessage(
                "websocket",
                "webui",
                "draft",
                "predecessor",
                metadata={"webui": True, "webui_turn_id": "turn_4"},
            )
            predecessor = asyncio.create_task(loop._dispatch(msg))
            await asyncio.wait_for(entered.wait(), 5)
            active = loop.run_control.active_run(KEY)
            assert active
            args.update(target_run_id=active.run_id, target_turn_id=active.turn_id)
        prefs = loop.set_next_turn_model_preset(KEY, "direct")
        # Desktop and Mobile confirm the same revision with distinct operation IDs.
        results = await asyncio.gather(
            *(
                runtime.dispatcher.confirm_dispatch(operation_id=device, **args)
                for device in ("desktop", "mobile")
            ),
            return_exceptions=True,
        )
        assert [r.code for r in results if isinstance(r, DispatchError)] == ["duplicate_step_claim"]
        (result,) = (r for r in results if not isinstance(r, BaseException))
        assert result["status"] in ("authorized", "queued", "consumed")
        await asyncio.wait_for(entered.wait(), 5)
        assert prefs and read_preferences(dest, KEY) == prefs
        direct = asyncio.create_task(loop.execute_turn(turn("direct"))) if mode == "start" else None
        resume.set()
        if predecessor:
            await asyncio.wait_for(predecessor, 8)
        async with asyncio.timeout(8):
            while runtime.tasks:
                await asyncio.gather(*runtime.tasks)
                await asyncio.sleep(0)  # Allow task-discard callbacks to run even for completed tasks.
        (item,) = await runtime.dispatcher.list_active_dispatches("p")
        assert item["status"] == "consumed", item
        if direct is None:
            assert read_preferences(dest, KEY) == prefs
            direct = asyncio.create_task(loop.execute_turn(turn("direct")))
        assert (await direct).content == "from openai/o3"
        assert read_preferences(dest, KEY) is None
        assert models[:-1] and set(models[:-1]) == {"openai/gpt-4.1"}
        assert str(dest.source.load_source_snapshot(KEY).events).count("Draft cost") == 1
    finally:
        resume.set()
        await runtime.close()
        await composition.aclose()


if __name__ == "__main__":
    asyncio.run(interrupt(Path(sys.argv[1]), sys.argv[2], sys.argv[3]))
