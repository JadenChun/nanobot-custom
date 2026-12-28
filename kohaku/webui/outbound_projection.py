"""Project agent runtime events onto the WebUI wire protocol."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, cast

from loguru import logger

from kohaku.bus.events import CommittedUserInput, OutboundMessage
from kohaku.bus.outbound_events import (
    ContextCompactionEvent,
    ContextUsageEvent,
    DelegatedChildEvent,
    DelegatedChildStreamEvent,
    ExternalApprovalEvent,
    GoalStateSyncEvent,
    GoalStatusEvent,
    MessageAdmittedEvent,
    ProcessStateEvent,
    ProgressEvent,
    RetryStatusEvent,
    RetryWaitEvent,
    RunStateEvent,
    RuntimeModelUpdatedEvent,
    SessionUpdatedEvent,
    StopTargetEvent,
    TurnEndEvent,
    TurnModelUpdatedEvent,
    UserInputEvent,
    WebUIAdmissionRejectedEvent,
)
from kohaku.events import AgentEvent
from kohaku.session.source_store import SourceState
from kohaku.session.webui_turns import clear_websocket_turn_if_current
from kohaku.webui.metadata import (
    WEBSOCKET_TURN_OWNER_METADATA_KEY,
    WEBUI_DISPLAY_SOURCE_KEY,
    WEBUI_SYSTEM_COMMAND_TURN_PREFIX,
    WEBUI_TURN_METADATA_KEY,
)
from kohaku.webui.outbound_wire import (
    WebUIWirePayload,
    WebUIWirePersistence,
    encode_delegated_child,
    encode_delegated_child_stream,
    encode_external_approval,
    encode_process_state,
    encode_run_state,
    encode_stop_target,
    encode_turn_end,
    project_notification,
)
from kohaku.webui.session_identity import webui_session_key
from kohaku.webui.session_projection import WebUISessionProjection
from kohaku.workspace_access_recovery import FolderAccessRequest, WorkspaceScopePayload

if TYPE_CHECKING:
    from websockets.asyncio.server import ServerConnection

    from kohaku.security.desktop_permissions import WorkspacePermissionProjection
    from kohaku.session.harness_binding import HarnessBindingPayload

class WebUIOutboundTransport(Protocol):
    """Wire operations required by the outbound application projector."""

    def webui_subscribers(self, chat_id: str) -> tuple[ServerConnection, ...]: ...

    def persist_committed_user_input(
        self,
        chat_id: str,
        user_input: CommittedUserInput,
        metadata: dict[str, Any],
    ) -> None: ...

    async def send_runtime_model_updated(
        self,
        *,
        model_name: str | None,
        model_preset: str | None = None,
    ) -> None: ...

    async def send_turn_model_updated(
        self,
        chat_id: str,
        *,
        model_name: str,
        model_preset: str | None = None,
        context_window_tokens: int | None = None,
        fallback: bool = False,
    ) -> None: ...

    async def send_user_input(
        self,
        chat_id: str,
        *,
        content: str,
        created_at_ms: int,
        provenance: dict[str, Any],
    ) -> None: ...

    async def send_admission_rejected(
        self,
        chat_id: str,
        *,
        detail: str,
        reason: str,
        turn_id: str | None = None,
    ) -> None: ...

    async def send_payload(
        self,
        chat_id: str,
        payload: WebUIWirePayload,
        *,
        persistence: WebUIWirePersistence,
        metadata: dict[str, Any] | None = None,
        turn_owner: str | None = None,
    ) -> None: ...

    async def send_goal_state(self, chat_id: str, blob: dict[str, Any]) -> None: ...

    async def send_goal_status(
        self,
        chat_id: str,
        status: str,
        *,
        started_at: float | None = None,
        turn_id: str | None = None,
    ) -> None: ...

    async def send_session_updated(
        self,
        chat_id: str,
        *,
        scope: str | None = None,
        workspace_scope: WorkspaceScopePayload | None = None,
        next_workspace_scope: WorkspaceScopePayload | None = None,
        next_turn_revision: int | None = None,
        workspace_access_request: FolderAccessRequest | None = None,
        workspace_permissions: WorkspacePermissionProjection | None = None,
        harness_binding: HarnessBindingPayload | None = None,
    ) -> None: ...

    async def send_file_edit_events(
        self,
        chat_id: str,
        edits: list[dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> None: ...

    async def send_projected_message(
        self,
        msg: OutboundMessage,
        progress_event: ProgressEvent | None,
    ) -> None: ...


def _delegated_display_metadata(
    chat_id: str,
    event: DelegatedChildEvent,
    metadata: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Bind delegated activity archival to its typed root lifetime."""
    session_key = webui_session_key(chat_id)
    raw_source = (metadata or {}).get(WEBUI_DISPLAY_SOURCE_KEY)
    source: SourceState | None = None
    if isinstance(raw_source, SourceState) and raw_source.session_key == session_key:
        source = raw_source
    elif (
        event.root_key == session_key
        and isinstance(event.root_store_identity, str)
        and event.root_store_identity
        and isinstance(event.root_incarnation, str)
        and event.root_incarnation
    ):
        source = SourceState(
            store_identity=event.root_store_identity,
            session_key=session_key,
            incarnation=event.root_incarnation,
            revision=0,
            generation=event.root_generation,
            checkpoint_id=None,
            checkpoint_fingerprint="",
        )
    if source is None:
        return None
    out: dict[str, Any] = {WEBUI_DISPLAY_SOURCE_KEY: source}
    turn_id = event.turn_id or (metadata or {}).get(WEBUI_TURN_METADATA_KEY)
    if isinstance(turn_id, str) and turn_id:
        out[WEBUI_TURN_METADATA_KEY] = turn_id
    return out


class WebUIOutboundProjector:
    """Interpret runtime events without coupling that state machine to the channel."""

    def __init__(
        self,
        transport: WebUIOutboundTransport,
        session_projection: WebUISessionProjection,
        *,
        on_outbound_event: Callable[[str, AgentEvent], None] | None = None,
    ) -> None:
        self._transport = transport
        self._session_projection = session_projection
        self._on_outbound_event = on_outbound_event

    async def hydrate(self, chat_id: str) -> None:
        """Replay reconnect state through the existing stable wire operations."""
        for event in self._session_projection.hydration_events(
            webui_session_key(chat_id),
            chat_id,
        ):
            if event["event"] == "goal_state":
                await self._transport.send_goal_state(chat_id, event["goal_state"])
                continue
            if event["event"] == "stop_target":
                target = event.get("stop_target")
                await self._transport.send_payload(
                    chat_id,
                    cast(WebUIWirePayload, encode_stop_target(
                        chat_id,
                        StopTargetEvent(
                            stop_target=(
                                cast(dict[str, object], target)
                                if isinstance(target, dict) else None
                            ),
                        ),
                    )),
                    persistence="transient",
                )
                continue
            if event["event"] == "run_state":
                await self._transport.send_payload(
                    chat_id,
                    cast(WebUIWirePayload, {
                        "event": "run_state",
                        "chat_id": chat_id,
                        "run_state": event.get("run_state"),
                    }),
                    persistence="transient",
                )
                continue
            await self._transport.send_goal_status(
                chat_id,
                "running",
                started_at=event["started_at"],
                turn_id=event.get("turn_id"),
            )

    async def send(self, msg: OutboundMessage) -> None:
        event = msg.event
        if (
            self._on_outbound_event is not None
            and isinstance(
                event,
                (RunStateEvent, ExternalApprovalEvent, SessionUpdatedEvent, TurnEndEvent),
            )
        ):
            self._on_outbound_event(webui_session_key(msg.chat_id), event)
        if isinstance(event, RetryWaitEvent):
            return
        progress_event = event if isinstance(event, ProgressEvent) else None
        if isinstance(event, RuntimeModelUpdatedEvent):
            await self._transport.send_runtime_model_updated(
                model_name=event.model,
                model_preset=event.model_preset,
            )
            return
        if isinstance(event, DelegatedChildStreamEvent):
            # Live child output is only useful to a viewer that is watching now.
            if self._transport.webui_subscribers(msg.chat_id):
                await self._transport.send_payload(
                    msg.chat_id,
                    cast(WebUIWirePayload, encode_delegated_child_stream(msg.chat_id, event)),
                    persistence="transient",
                )
            return

        if isinstance(event, ProcessStateEvent):
            if event.process["session_key"] == webui_session_key(msg.chat_id):
                await self._transport.send_payload(
                    msg.chat_id, encode_process_state(msg.chat_id, event), persistence="transient",
                )
            return

        conns = list(self._transport.webui_subscribers(msg.chat_id))
        if not conns:
            quiet_events = (
                ProgressEvent,
                RetryStatusEvent,
                UserInputEvent,
                TurnEndEvent,
                SessionUpdatedEvent,
                GoalStatusEvent,
                GoalStateSyncEvent,
                ContextCompactionEvent,
                ContextUsageEvent,
                WebUIAdmissionRejectedEvent,
                RunStateEvent,
            )
            log = (
                logger.debug
                if isinstance(event, quiet_events)
                else logger.warning
            )
            log("no active subscribers for chat_id={}", msg.chat_id)

        if isinstance(event, TurnModelUpdatedEvent):
            if conns:
                await self._transport.send_turn_model_updated(
                    msg.chat_id,
                    model_name=event.model,
                    model_preset=event.model_preset,
                    context_window_tokens=event.context_window_tokens,
                    fallback=event.fallback,
                )
            return
        if isinstance(event, DelegatedChildEvent):
            delegated_metadata = _delegated_display_metadata(msg.chat_id, event, msg.metadata)
            payload = cast(WebUIWirePayload, encode_delegated_child(msg.chat_id, event))
            if delegated_metadata is not None:
                await self._transport.send_payload(
                    msg.chat_id,
                    payload,
                    persistence="turn_activity",
                    metadata=delegated_metadata,
                )
            else:
                await self._transport.send_payload(
                    msg.chat_id,
                    payload,
                    persistence="turn_activity",
                )
            return
        if isinstance(event, StopTargetEvent):
            await self._transport.send_payload(
                msg.chat_id,
                cast(WebUIWirePayload, encode_stop_target(msg.chat_id, event)),
                persistence="transient",
            )
            return
        if isinstance(event, RunStateEvent):
            await self._transport.send_payload(
                msg.chat_id,
                cast(WebUIWirePayload, encode_run_state(msg.chat_id, event)),
                persistence="transient",
            )
            return
        if isinstance(event, MessageAdmittedEvent):
            if event.input is not None:
                self._transport.persist_committed_user_input(msg.chat_id, event.input, msg.metadata)
            if conns:
                await self._transport.send_payload(
                    msg.chat_id,
                    cast(WebUIWirePayload, {
                        "event": "message_admitted",
                        "chat_id": msg.chat_id,
                        **({"turn_id": event.turn_id} if event.turn_id else {}),
                        **({"attempt_id": event.attempt_id} if event.attempt_id else {}),
                        **({"session_key": event.session_key} if event.session_key else {}),
                        **(
                            {"session_incarnation": event.session_incarnation}
                            if event.session_incarnation else {}
                        ),
                        **(
                            {"active_turn_id": event.active_turn_id}
                            if event.active_turn_id else {}
                        ),
                        "starts_turn": event.starts_turn,
                        **({"input_attempt_proof": event.input_attempt_proof.to_dict()}
                           if event.input_attempt_proof is not None else {}),
                    }),
                    persistence="transient",
                )
            return
        if isinstance(event, UserInputEvent):
            if event.input is not None:
                input_metadata = dict(msg.metadata)
                session_message = event.provenance.get("session_message")
                if isinstance(session_message, dict):
                    input_metadata["session_message"] = session_message
                self._transport.persist_committed_user_input(
                    msg.chat_id, event.input, input_metadata,
                )
            if conns:
                await self._transport.send_user_input(
                    msg.chat_id,
                    content=event.content,
                    created_at_ms=event.created_at_ms,
                    provenance=event.provenance,
                )
            return
        if isinstance(event, WebUIAdmissionRejectedEvent):
            if conns:
                await self._transport.send_admission_rejected(
                    msg.chat_id,
                    detail=event.detail,
                    reason=event.reason,
                    turn_id=event.turn_id,
                )
            return
        notification = project_notification(msg.chat_id, event, msg.metadata)
        if notification is not None:
            if conns or notification.deliver_offline:
                kwargs: dict[str, Any] = (
                    {"metadata": {key: value for key, value in msg.metadata.items()
                                  if key not in {"_webui_input_attempt", "_input_attempt"}}}
                    if notification.attach_turn_metadata else {}
                )
                await self._transport.send_payload(
                    msg.chat_id, notification.payload,
                    persistence=notification.persistence,
                    **kwargs,
                )
            return
        if isinstance(event, GoalStateSyncEvent):
            if conns:
                await self._transport.send_goal_state(
                    msg.chat_id,
                    event.goal_state or {"active": False},
                )
            return
        if isinstance(event, GoalStatusEvent):
            turn_id = (msg.metadata or {}).get(WEBUI_TURN_METADATA_KEY)
            current_turn_id = turn_id if isinstance(turn_id, str) else None
            turn_owner = (msg.metadata or {}).get(WEBSOCKET_TURN_OWNER_METADATA_KEY)
            current_turn_owner = turn_owner if isinstance(turn_owner, str) else None
            try:
                if conns and event.status in ("running", "idle"):
                    await self._transport.send_goal_status(
                        msg.chat_id,
                        event.status,
                        started_at=event.started_at,
                        turn_id=current_turn_id,
                    )
            finally:
                if event.status == "idle":
                    clear_websocket_turn_if_current(
                        msg.chat_id,
                        current_turn_owner,
                        preserve_persistence_failure=True,
                    )
            return
        if isinstance(event, TurnEndEvent):
            turn_id = (msg.metadata or {}).get(WEBUI_TURN_METADATA_KEY)
            session_update_scope = (
                "metadata"
                if isinstance(turn_id, str)
                and turn_id.startswith(WEBUI_SYSTEM_COMMAND_TURN_PREFIX)
                else "thread"
            )
            turn_owner = (msg.metadata or {}).get(WEBSOCKET_TURN_OWNER_METADATA_KEY)
            await self._transport.send_payload(
                msg.chat_id,
                encode_turn_end(msg.chat_id, event, msg.metadata),
                persistence="turn_complete",
                metadata=msg.metadata,
                turn_owner=turn_owner if isinstance(turn_owner, str) else None,
            )
            await self._transport.send_session_updated(msg.chat_id, scope=session_update_scope)
            return
        if isinstance(event, ExternalApprovalEvent):
            await self._transport.send_payload(
                msg.chat_id, encode_external_approval(msg.chat_id, event), persistence="transient",
                metadata=msg.metadata,
            )
            return
        if isinstance(event, SessionUpdatedEvent):
            if conns:
                await self._transport.send_session_updated(
                    msg.chat_id,
                    scope=event.scope,
                    workspace_scope=event.workspace_scope,
                    workspace_access_request=event.workspace_access_request,
                    workspace_permissions=event.workspace_permissions,
                    harness_binding=event.harness_binding,

                )
            return
        if progress_event and progress_event.file_edit_events:
            await self._transport.send_file_edit_events(
                msg.chat_id,
                progress_event.file_edit_events,
                msg.metadata,
            )
            return
        await self._transport.send_projected_message(msg, progress_event)
