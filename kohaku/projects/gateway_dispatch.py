"""Gateway adapters for destination-owned delivery and settlement."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from kohaku.agent.run_control import RunStopTarget
from kohaku.agent.turn import TurnRequest, TurnSource
from kohaku.bus.events import InboundMessage
from kohaku.config.schema import Config
from kohaku.projects.approval_policy import HomeApprovalPolicy
from kohaku.projects.checkout_overlap import Root, Writer, WriterInventory
from kohaku.projects.dispatcher import DispatchCapabilities, ProjectsDispatcher
from kohaku.projects.model_routing import (
    ModelRoutingError,
    ResolvedModelChoice,
    resolve_routing_choice,
)
from kohaku.projects.protocols import SavedSourceStateLike
from kohaku.projects.reuse_policy import extract_workspace_scope_fields
from kohaku.session.pending_followups import ROUTED_STEER_SENDER, restore_pending_followup_id
from kohaku.session.routed_queue import DestinationRoutedQueue, RoutedInputRecord
from kohaku.session.webui_turns import websocket_turn_id, websocket_turn_reserved
from kohaku.webui.metadata import (
    WEBUI_DISPLAY_ON_COMMIT_KEY,
    WEBUI_REQUEST_INTENT_METADATA_KEY,
    WEBUI_SOURCE_TOKEN_METADATA_KEY,
    WEBUI_TARGET_TURN_METADATA_KEY,
    WEBUI_TURN_METADATA_KEY,
)

if TYPE_CHECKING:
    from kohaku.agent.loop import AgentLoop
    from kohaku.agent.tools.exec_session import ExecSessionManager
    from kohaku.projects.invalidation import ProjectsInvalidationCoordinator
    from kohaku.projects.store import WorkStore


class GatewayDispatch:
    def __init__(
        self,
        store: WorkStore,
        agent: AgentLoop,
        config: Config,
        processes: ExecSessionManager,
        invalidator: ProjectsInvalidationCoordinator,
        *, config_provider: Callable[[], Config] | None = None,
    ) -> None:
        self.agent = agent
        self.config = config
        self.approval = HomeApprovalPolicy(agent, config_provider or (lambda: config))
        self.processes = processes
        self.invalidator = invalidator
        self.followups: dict[str, RoutedInputRecord] = {}
        self.tasks: set[asyncio.Task[None]] = set()
        self.queue = DestinationRoutedQueue(
            agent.sessions.routed_backend,
            active_steer=self.active_steer,
            deliver_steer=self.steer,
            direct_pending=self.direct_pending,
            wake_turn=lambda row: self.spawn(self.execute(row)),
        )
        self.dispatcher = ProjectsDispatcher(
            store,
            self.queue,
            config=config,
            source_reader=agent.sessions,
            on_queued=self.check_idle_destination,
            capabilities=DispatchCapabilities(True, True, True),
            approval=self.approval,
            writers=self.writers,
            active_model=self.active_model,
            settle_interrupted=self.settle_interrupted,
        )

    async def settle_interrupted(self, expected: SavedSourceStateLike) -> bool:
        """Settle dangling tool calls after explicit owner dispatch confirmation."""
        from kohaku.bus.outbound_events import RecoveryStateEvent, outbound_message_for_event
        from kohaku.session.execution_owner import ExecutionBusyError
        from kohaku.session.recovery import RecoveryCoordinator, recovery_state_from_metadata
        from kohaku.session.source import SourceValidationError
        from kohaku.session.source_store import SourceState
        from kohaku.webui.session_identity import webui_chat_id

        if not isinstance(expected, SourceState):
            return False
        session_key = expected.session_key
        backend = self.agent.sessions.source_backend(session_key)
        if backend is None:
            return False
        header_meta = self.agent.sessions.read_session_metadata(session_key)
        raw_meta = header_meta.get("metadata") if header_meta else None
        meta: dict[str, Any] = cast(dict[str, Any], raw_meta) if isinstance(raw_meta, dict) else {}
        prior_state = recovery_state_from_metadata(meta)
        try:
            await asyncio.to_thread(
                backend.source.acknowledge_interrupted_execution, session_key, expected=expected
            )
        except (SourceValidationError, ExecutionBusyError):
            return False
        self.agent.sessions.invalidate(session_key)
        RecoveryCoordinator._close_orphaned_canonical_webui_tail(session_key, meta)
        chat_id = webui_chat_id(session_key)
        bus = cast(Any, getattr(self.agent, "bus", None))
        if chat_id and bus is not None and prior_state is not None:
            recovery_id = prior_state.get("recovery_id")
            if isinstance(recovery_id, str) and recovery_id:
                await bus.publish_outbound(
                    outbound_message_for_event(
                        channel="websocket",
                        chat_id=chat_id,
                        event=RecoveryStateEvent(
                            status="recovered",
                            recovery_id=recovery_id,
                            reason="acknowledged",
                        ),
                    )
                )
        return True

    async def start(self) -> None:
        # A previous process cannot still own a live mailbox or a scheduled wake.
        # Never resubmit an authorized attempt from its receipt. A gate that never
        # returned never woke anything, so it is held rather than ambiguous.
        from kohaku.projects.creation import ProjectCreation

        try:
            await ProjectCreation(self).startup_sweep()
        except Exception:
            logger.warning("Projects creation startup sweep requires owner review")
        await self.dispatcher.reconcile_all_pending(interrupt_delivery=True)
        # A restart must never turn an uncertain send into another first instruction.
        await self.dispatcher.store.run_write(lambda c: c.execute(
            """UPDATE work_proposals SET state='uncertain',
               reason='Delivery interrupted. Check the session in Projects.'
               WHERE state='sending'"""
        ).rowcount)
        self.agent.on_turn_settled = lambda key, turn, clean: self.spawn(
            self.settle(key, turn, clean)
        )
        self.agent.on_followups_consumed = self.followups_consumed

    def check_idle_destination(self, key: str) -> None:
        # The predecessor may have settled between confirmation and the queue commit.
        if self.agent.run_control.active_run(key) is not None:
            return
        meta = self.agent.sessions.read_saved_source_metadata(key)
        if meta and meta.has_execution_lease:
            return
        settled = meta.last_settled_turn if meta else None
        self.spawn(
            self.settle(
                key,
                settled.turn_id if settled else None,
                bool(settled and settled.disposition == "completed"),
            )
        )

    async def close(self) -> None:
        self.agent.on_turn_settled = None
        self.agent.on_followups_consumed = None
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    def spawn(self, work: Coroutine[Any, Any, None]) -> None:
        def done(task: asyncio.Task[None]) -> None:
            self.tasks.discard(task)
            if not task.cancelled() and (error := task.exception()):
                logger.opt(exception=error).error("Routed delivery requires reconciliation")

        task = asyncio.create_task(work)
        self.tasks.add(task)
        task.add_done_callback(done)

    async def writers(self) -> WriterInventory:
        sessions = self.agent.sessions
        assignments = await self.dispatcher.store.list_assignments(active_only=True)
        roots: dict[str, Root] = {}
        linked: set[str] = set()
        idle: set[str] = set()
        labels: dict[str, str] = {}
        queued = {
            row.session_key for row in await asyncio.to_thread(self.queue.snapshot_records)
            if row.status in {"queued", "authorized", "unconfirmed"}
        }
        processes = await self.processes.active_writer_roots()
        for assignment in assignments:
            key = assignment.origin.session_key
            meta = sessions.read_saved_source_metadata(key)
            if meta and assignment.origin.same_origin(meta.state):
                linked.add(key)
                handle = self.agent.run_control.active_run(key)
                # A paused turn keeps its lease. Helpers and processes count separately.
                quiet = (
                    handle.state == "waiting_approval" if handle else
                    not meta.has_execution_lease
                    and not websocket_turn_reserved(key.removeprefix("websocket:"))
                )
                if quiet and not meta.recovery_required and key not in queued:
                    idle.add(assignment.id)
                else:
                    header = sessions.read_session_metadata(key) or {}
                    title = header.get("metadata", {}).get("title")
                    labels[assignment.id] = (
                        title.strip() if isinstance(title, str) and title.strip() else assignment.role
                    )
                roots[assignment.id] = (
                    extract_workspace_scope_fields(meta.workspace_scope)[0]
                    if meta.workspace_scope_present
                    else self.config.workspace_path
                )
        others = [
            Writer(owner or "background", cwd, "process")
            for owner, cwd in processes
        ]
        children = self.agent.delegated_writer_roots()
        if children is None or children or self.agent.subagents.get_running_count():
            others.append(Writer("delegated work", None, "helper"))
        for key in self.agent.run_control.active_keys():
            handle = self.agent.run_control.active_run(key)
            if handle:
                if key not in linked and handle.state != "waiting_approval":
                    others.append(
                        Writer(key, extract_workspace_scope_fields(handle.workspace_scope)[0])
                    )
                others.extend(Writer(child, None, "helper") for child in handle.active_children)
        return WriterInventory(roots, tuple(others), frozenset(idle), labels)

    def direct_pending(self, row: RoutedInputRecord) -> bool:
        if self.agent.pending_approvals_for_key(row.session_key):
            return True
        chat = row.session_key.removeprefix("websocket:")
        return websocket_turn_reserved(chat) and (
            row.mode == "start" or websocket_turn_id(chat) != row.predecessor_turn_id
        )

    def active_steer(self, key: str) -> tuple[str, str] | None:
        handle = self.agent.run_control.active_run(key)
        if handle and handle.can_steer and not handle.cancel_requested and handle.turn_id:
            return handle.run_id, handle.turn_id
        return None

    def active_model(self, key: str, run: str) -> ResolvedModelChoice | None:
        handle = self.agent.run_control.active_run(key)
        if not handle or handle.run_id != run or not handle.runtime:
            return None
        runtime = handle.runtime
        try:
            choice = resolve_routing_choice(
                self.config,
                preset_name=runtime.model_preset or "default",
                reasoning_effort=runtime.generation.reasoning_effort,
            )
        except ModelRoutingError:
            return None
        if (choice.provider, choice.model) != (runtime.provider.provider_name, runtime.model):
            return None
        return choice

    async def steer(self, row: RoutedInputRecord) -> bool:
        assert row.followup_id and row.target_turn_id and row.target_run_id
        channel, _, chat = row.session_key.partition(":")
        msg = InboundMessage(
            channel,
            ROUTED_STEER_SENDER,
            chat,
            row.instruction,
            require_existing_session=True,
            metadata={
                "webui": True,
                WEBUI_SOURCE_TOKEN_METADATA_KEY: row.source_origin.token,
                WEBUI_REQUEST_INTENT_METADATA_KEY: "steer",
                WEBUI_TARGET_TURN_METADATA_KEY: row.target_turn_id,
                WEBUI_DISPLAY_ON_COMMIT_KEY: True, "_home_dispatch": row.action_id,
            },
        )
        restore_pending_followup_id(msg, row.followup_id)
        self.followups[row.followup_id] = row
        accepted = False
        try:
            accepted = await self.agent.run_control.enqueue_steer(
                row.session_key,
                msg,
                turn_id=row.target_turn_id,
                exact_target=RunStopTarget(
                    chat, row.source_origin.incarnation, row.target_turn_id, row.target_run_id
                ),
            )
        finally:
            if accepted is not True:
                # The queue records this attempt as unconfirmed; settlement must not
                # act on the stale authorized copy.
                self.followups.pop(row.followup_id, None)
        return accepted

    def followups_consumed(self, key: str, identifiers: tuple[str, ...]) -> None:
        for identifier in identifiers:
            row = self.followups.get(identifier)
            if row and row.session_key == key:
                # Persistence is synchronous. A failed write keeps the mapping, so
                # settlement later marks it unconfirmed; delivery is never inferred.
                # Never raise into the agent loop's acknowledgement callback.
                try:
                    consumed = self.queue.confirm_consumed(
                        key, row.action_id, delivery_id=identifier
                    )
                except Exception:
                    logger.warning("Dispatch consumption not recorded; it stays unconfirmed")
                    continue
                del self.followups[identifier]
                self.publish(consumed)

    def publish(self, row: RoutedInputRecord) -> None:
        self.invalidator.notify_work_changed(session_key=row.session_key)

    async def execute(self, row: RoutedInputRecord) -> None:
        assert row.admitted_turn_id
        key = row.session_key

        def committed() -> None:
            assert row.admitted_turn_id
            receipt = self.queue.confirm_consumed(
                key, row.action_id, delivery_id=row.admitted_turn_id
            )
            self.publish(receipt)

        try:
            binding = row.one_action_model_binding
            if binding:
                current = resolve_routing_choice(
                    self.config,
                    preset_name=binding.preset,
                    reasoning_effort=binding.reasoning_effort,
                )
                if (
                    current.model_dump(include=set(type(binding).model_fields))
                    != binding.model_dump()
                ):
                    raise ValueError("Routed model binding changed before admission")
            await self.agent.execute_turn(
                TurnRequest(
                    content=row.instruction,
                    session_key=key,
                    source=TurnSource.GATEWAY,
                    expected_source_state=row.source_origin.expected_state(),
                    metadata={
                        "webui": True,
                        WEBUI_TURN_METADATA_KEY: row.admitted_turn_id,
                        WEBUI_DISPLAY_ON_COMMIT_KEY: True, "_home_dispatch": row.action_id,
                    },
                ),
                one_action_model_binding=row.one_action_model_binding,
                routed_turn=True,
                routed_event_count=row.authorized_event_count,
                routed_committed=committed,
            )
        finally:
            current = self.queue.lookup_receipt(key, row.action_id)
            if current and current.status == "authorized":
                self.publish(self.queue.mark_uncertain(current))

    async def settle(self, key: str, turn: str | None, clean: bool) -> None:
        for identifier, pending in tuple(self.followups.items()):
            if pending.session_key == key and pending.target_turn_id == turn:
                del self.followups[identifier]
                self.publish(self.queue.mark_uncertain(pending))
        row = await self.queue.release_next_eligible(
            key,
            pre_release_gate=self.dispatcher.pre_release_gate,
            settled_predecessor=turn,
            stopped=not clean,
        )
        if row:
            self.publish(row)
