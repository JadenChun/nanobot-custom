"""Session turn helpers for WebUI-capable WebSocket sessions."""

from __future__ import annotations

import re
import time
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from loguru import logger

from kohaku.agent.tools.context import current_request_context
from kohaku.agent.turn_delivery import TurnRoute
from kohaku.bus.events import InboundMessage
from kohaku.bus.outbound_events import (
    GoalStateSyncEvent,
    GoalStatusEvent,
    MessageAdmittedEvent,
    ProcessStateEvent,
    RuntimeModelUpdatedEvent,
    SessionUpdatedEvent,
    TurnEndEvent,
    TurnModelUpdatedEvent,
    UserInputEvent,
    outbound_message_for_event,
    process_payload,
)
from kohaku.bus.queue import MessageBus
from kohaku.bus.runtime_events import (
    GoalStateChanged,
    InjectionCommitted,
    ProcessStateChanged,
    RuntimeEventContext,
    RuntimeModelChanged,
    SessionTurnStarted,
    TurnCompleted,
    TurnRunStatusChanged,
    TurnRuntimeAdmitted,
    UserInputAccepted,
    UserInputCommitted,
)
from kohaku.llm_usage.context import llm_usage_source
from kohaku.providers.base import ContextUsageSnapshot, LLMProvider, LLMUsage, ProviderCallContext
from kohaku.providers.fallback_provider import FallbackModelObserver
from kohaku.providers.request_budget import derive_provider_request_limits
from kohaku.runtime_context import public_history_message
from kohaku.session.goal_state import goal_state_ws_blob
from kohaku.session.history_visibility import is_hidden_history_message
from kohaku.session.manager import Session, SessionManager
from kohaku.session.recovery import RecoveryCoordinator
from kohaku.session.session_handles import session_handle_for_name
from kohaku.session.session_messages import (
    SessionMessageEnvelope,
    session_message_envelope,
)
from kohaku.session.source_store import SourceState
from kohaku.utils.helpers import strip_think, truncate_text
from kohaku.utils.llm_runtime import LLMRuntime
from kohaku.utils.runtime import CONTEXT_BUDGET_ERROR_MESSAGE
from kohaku.webui.metadata import (
    WEBSOCKET_TURN_OWNER_METADATA_KEY,
    WEBUI_DISPLAY_SOURCE_KEY,
    WEBUI_REQUEST_INTENT_METADATA_KEY,
    WEBUI_TURN_METADATA_KEY,
)
from kohaku.webui.session_identity import is_webui_session_key
from kohaku.webui.transcript import append_session_message_input

if TYPE_CHECKING:
    from kohaku.session.workspace_access_continuation import (
        WorkspaceAccessContinuationReference,
    )

WEBUI_SESSION_METADATA_KEY = "webui"
WEBUI_TITLE_METADATA_KEY = "title"
WEBUI_TITLE_USER_EDITED_METADATA_KEY = "title_user_edited"
TITLE_MAX_CHARS = 60
TITLE_GENERATION_MAX_TOKENS = 96
TITLE_GENERATION_REASONING_EFFORT = "none"

# Latest active turn projection per ``chat_id`` (websocket only). It survives browser refresh
# while the gateway process stays up and is implicitly dropped on restart.
_WEBSOCKET_TURN_WALL_STARTED_AT: dict[str, float] = {}
_WEBSOCKET_TURN_IDS: dict[str, str] = {}
_WEBSOCKET_TURN_OWNERS: dict[str, str] = {}
# Owner-projected Stop state survives a reconnect while the turn settles.
_WEBSOCKET_TURN_STOPPING: set[str] = set()


@dataclass(frozen=True)
class _WebsocketTurn:
    started_at: float
    turn_id: str | None
    workspace_scope: dict[str, Any] | None = None
    transcript_persistence_failed: bool = False
    continuation_reference: WorkspaceAccessContinuationReference | None = None
    continuation_admitted: bool = False


# All in-flight lifecycle owners per chat, in admission order. The three maps
# above remain the latest-owner projection consumed by the HTTP API.
_WEBSOCKET_ACTIVE_TURNS: dict[str, dict[str, _WebsocketTurn]] = {}


def _session_message_public_metadata(
    envelope: SessionMessageEnvelope,
) -> dict[str, Any]:
    source = session_handle_for_name(
        envelope["source_session_key"],
        envelope["source_handle"],
    )
    return {
        "message_id": envelope["message_id"],
        "session": source.public_payload(),
    }


def _validated_llm_runtime(value: object) -> LLMRuntime | None:
    """Keep runtime-event consumers defensive if an external publisher violates the contract."""
    return value if isinstance(value, LLMRuntime) else None


def _sync_websocket_turn_projection(chat_id: str) -> None:
    turns = _WEBSOCKET_ACTIVE_TURNS.get(chat_id)
    if not turns:
        _WEBSOCKET_ACTIVE_TURNS.pop(chat_id, None)
        _WEBSOCKET_TURN_WALL_STARTED_AT.pop(chat_id, None)
        _WEBSOCKET_TURN_IDS.pop(chat_id, None)
        _WEBSOCKET_TURN_OWNERS.pop(chat_id, None)
        _WEBSOCKET_TURN_STOPPING.discard(chat_id)
        return

    owner = next(reversed(turns))
    turn = turns[owner]
    _WEBSOCKET_TURN_WALL_STARTED_AT[chat_id] = turn.started_at
    _WEBSOCKET_TURN_OWNERS[chat_id] = owner
    if turn.turn_id is None:
        _WEBSOCKET_TURN_IDS.pop(chat_id, None)
    else:
        _WEBSOCKET_TURN_IDS[chat_id] = turn.turn_id


def mark_webui_session(session: Session, metadata: dict[str, Any]) -> bool:
    """Persist a WebUI marker only when the inbound websocket frame opted in."""
    if metadata.get(WEBUI_SESSION_METADATA_KEY) is not True:
        return False
    session.metadata[WEBUI_SESSION_METADATA_KEY] = True
    return True


def clean_generated_title(raw: str | None) -> str:
    text = (raw or "").strip()
    if not text:
        return ""
    text = re.sub(r"^\s*(title|标题)\s*[:：]\s*", "", text, flags=re.IGNORECASE)
    text = text.strip().strip("\"'`“”‘’")
    text = strip_think(text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.rstrip("。.!！?？,，;；:")
    if len(text) > TITLE_MAX_CHARS:
        text = text[: TITLE_MAX_CHARS - 1].rstrip() + "…"
    return text


def _title_inputs(session: Session) -> tuple[str, str]:
    user_text = ""
    assistant_text = ""
    for message in session.messages:
        if message.get("_command") is True:
            continue
        if is_hidden_history_message(message):
            continue
        message = public_history_message(message)
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        content = strip_think(content)
        if not content:
            continue
        if role == "user" and not user_text:
            user_text = content.strip()
        elif role == "assistant" and not assistant_text:
            assistant_text = content.strip()
        if user_text and assistant_text:
            break
    return user_text, assistant_text


def _latest_title_inputs(session: Session) -> tuple[str, str]:
    """Latest user/assistant texts, for turns executed on a shared session."""
    user_text = ""
    assistant_text = ""
    for message in reversed(session.messages):
        if message.get("_command") is True:
            continue
        if is_hidden_history_message(message):
            continue
        message = public_history_message(message)
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        content = strip_think(content)
        if not content:
            continue
        if role == "user" and not user_text:
            user_text = content.strip()
        elif role == "assistant" and not assistant_text:
            assistant_text = content.strip()
        if user_text and assistant_text:
            break
    return user_text, assistant_text


async def maybe_generate_webui_title(
    *,
    sessions: SessionManager,
    session_key: str,
    provider: LLMProvider,
    model: str,
    target_session_key: str | None = None,
    runtime: LLMRuntime | None = None,
    allow_projected_target_create: bool = False,
) -> bool:
    """Generate and persist a short title for WebUI-owned sessions.

    ``session_key`` owns the conversation content. Under unified-session
    routing this is the shared session while WebUI renders per-chat sessions,
    so pass ``target_session_key`` to project the title onto that per-chat
    session instead of storing it on the shared one.
    """
    routed_session = sessions.read_session_snapshot(session_key)
    if routed_session is None:
        return False
    target_is_routed = target_session_key is None or target_session_key == session_key
    if target_is_routed or target_session_key is None:
        target_session = routed_session
    else:
        target_session = sessions.read_session_snapshot(target_session_key)
        if target_session is None:
            if not allow_projected_target_create:
                return False
            target_session = Session(target_session_key)
    if (
        routed_session.metadata.get(WEBUI_SESSION_METADATA_KEY) is not True
        and target_session.metadata.get(WEBUI_SESSION_METADATA_KEY) is not True
    ):
        return False
    if target_session.metadata.get(WEBUI_TITLE_USER_EDITED_METADATA_KEY) is True:
        return False
    current_title = target_session.metadata.get(WEBUI_TITLE_METADATA_KEY)
    if isinstance(current_title, str) and current_title.strip():
        cleaned_current_title = clean_generated_title(current_title)
        if cleaned_current_title:
            if cleaned_current_title != current_title:
                sessions.upsert_session_metadata(
                    target_session.key, {WEBUI_TITLE_METADATA_KEY: cleaned_current_title}
                )
            return False
        sessions.upsert_session_metadata(
            target_session.key, {}, removals=(WEBUI_TITLE_METADATA_KEY,)
        )

    if target_is_routed:
        user_text, assistant_text = _title_inputs(routed_session)
    else:
        # Shared-session content mixes every channel; generation runs right
        # after this turn, so its exchange is the latest pair.
        user_text, assistant_text = _latest_title_inputs(routed_session)
    if not user_text:
        return False

    prompt = (
        "Generate a concise title for this chat.\n"
        "Rules:\n"
        "- Use the same language as the user when practical.\n"
        "- 3 to 8 words.\n"
        "- No quotes.\n"
        "- No punctuation at the end.\n"
        "- Return only the title.\n\n"
        f"User: {truncate_text(user_text, 1_000)}"
    )
    if assistant_text:
        prompt += f"\nAssistant: {truncate_text(assistant_text, 1_000)}"

    call_provider = runtime.provider if runtime is not None else provider
    call_model = runtime.model if runtime is not None else model
    provider_context: ProviderCallContext | None = None
    if runtime is not None:
        provider_context = ProviderCallContext(
            request_limits=derive_provider_request_limits(
                runtime.context_window_tokens,
                TITLE_GENERATION_MAX_TOKENS,
            ),
            context_window_tokens=runtime.context_window_tokens,
        )

    try:
        with llm_usage_source("system"):
            request_kwargs: dict[str, Any] = {
                "tools": None,
                "model": call_model,
                "max_tokens": TITLE_GENERATION_MAX_TOKENS,
                "temperature": 0.2,
                "reasoning_effort": TITLE_GENERATION_REASONING_EFFORT,
                "retry_mode": "standard",
            }
            if provider_context is not None:
                request_kwargs["provider_context"] = provider_context
            response = await call_provider.chat_with_retry(
                [
                    {
                        "role": "system",
                        "content": (
                            "You write short, neutral chat titles. "
                            "Return only the title text."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                **request_kwargs,
            )
    except Exception:
        logger.debug("WebUI title generation failed")
        return False

    title = clean_generated_title(response.content)
    if not title or title.lower().startswith("error"):
        logger.debug("WebUI title generation returned no usable title")
        return False
    return sessions.upsert_session_metadata(
        target_session.key,
        {WEBUI_TITLE_METADATA_KEY: title},
        create_if_absent=allow_projected_target_create and not target_is_routed,
    )


async def maybe_generate_webui_title_after_turn(
    *,
    channel: str,
    chat_id: str,
    metadata: dict[str, Any],
    sessions: SessionManager,
    session_key: str,
    provider: LLMProvider,
    model: str,
    runtime: LLMRuntime | None = None,
) -> bool:
    if channel != "websocket" or metadata.get(WEBUI_SESSION_METADATA_KEY) is not True:
        return False
    origin_session_key = f"{channel}:{chat_id}"
    projected = origin_session_key != session_key
    allow_create = projected and sessions.read_session_metadata(session_key) is not None
    return await maybe_generate_webui_title(
        sessions=sessions,
        session_key=session_key,
        provider=provider,
        model=model,
        target_session_key=(
            origin_session_key if origin_session_key != session_key else None
        ),
        runtime=runtime,
        allow_projected_target_create=allow_create,
    )


def websocket_turn_wall_started_at(chat_id: str) -> float | None:
    """Return ``time.time()`` when the active user turn began, if still running."""
    return _WEBSOCKET_TURN_WALL_STARTED_AT.get(chat_id)


def websocket_turn_id(chat_id: str) -> str | None:
    """Return the WebUI identity of the active turn, when one was provided."""
    return _WEBSOCKET_TURN_IDS.get(chat_id)


def websocket_turn_stopping(chat_id: str) -> bool:
    """Whether the owner accepted Stop for the current turn and it is settling."""
    return chat_id in _WEBSOCKET_TURN_STOPPING


def mark_websocket_turn_stopping(chat_id: str, stopping: bool = True) -> None:
    """Project the owner Stop state for reconnect hydration."""
    if stopping:
        _WEBSOCKET_TURN_STOPPING.add(chat_id)
    else:
        _WEBSOCKET_TURN_STOPPING.discard(chat_id)


def bind_queued_websocket_turn_scope(
    chat_id: str,
    owner: str | None,
    workspace_scope: dict[str, Any],
) -> bool:
    """Bind the submitted scope before media or transcript work begins."""
    if not owner:
        return False
    turns = _WEBSOCKET_ACTIVE_TURNS.get(chat_id)
    if turns is None or owner not in turns:
        return False
    turns[owner] = replace(
        turns[owner],
        workspace_scope=dict(workspace_scope),
    )
    return True


def websocket_turn_reserved(chat_id: str) -> bool:
    """Whether an accepted turn already holds this chat's admission slot."""
    return bool(_WEBSOCKET_ACTIVE_TURNS.get(chat_id))


def activate_queued_websocket_turn(chat_id: str, owner: str | None) -> bool:
    """Publish a reserved turn only after its full admission checks pass."""
    if not owner or owner not in _WEBSOCKET_ACTIVE_TURNS.get(chat_id, {}):
        return False
    _sync_websocket_turn_projection(chat_id)
    return True


def websocket_turn_scope(chat_id: str) -> dict[str, Any] | None:
    """Return the captured workspace scope of the active WebUI turn."""
    owner = _WEBSOCKET_TURN_OWNERS.get(chat_id)
    turn = _WEBSOCKET_ACTIVE_TURNS.get(chat_id, {}).get(owner) if owner else None
    if turn is None or turn.workspace_scope is None:
        return None
    return dict(turn.workspace_scope)


def update_websocket_turn_scope(
    chat_id: str,
    workspace_scope: dict[str, Any],
    *,
    owner: str | None = None,
    turn_id: str | None = None,
) -> bool:
    """Sync the active WebUI turn's captured scope after an in-turn focus change."""
    turns = _WEBSOCKET_ACTIVE_TURNS.get(chat_id)
    if not turns:
        return False
    target_owner = owner or _WEBSOCKET_TURN_OWNERS.get(chat_id)
    if not target_owner or target_owner not in turns:
        return False
    turn = turns[target_owner]
    if turn_id is not None and turn.turn_id != turn_id:
        return False
    turns[target_owner] = replace(
        turn,
        workspace_scope=dict(workspace_scope),
    )
    return True


def upgrade_websocket_turn_scope_to_full(chat_id: str, project_path: str) -> bool:
    """Promote the active WebUI turn's captured scope from restricted to full on the same project."""
    owner = _WEBSOCKET_TURN_OWNERS.get(chat_id)
    turns = _WEBSOCKET_ACTIVE_TURNS.get(chat_id)
    if not owner or not turns:
        return False
    turn = turns.get(owner)
    if turn is None or turn.workspace_scope is None:
        return False
    if (
        turn.workspace_scope.get("access_mode") != "restricted"
        or turn.workspace_scope.get("project_path") != project_path
    ):
        return False
    turns[owner] = replace(
        turn,
        workspace_scope={**turn.workspace_scope, "access_mode": "full"},
    )
    return True


def register_queued_websocket_turn_if_idle(
    chat_id: str,
    turn_id: str | None,
    *,
    workspace_scope: dict[str, Any] | None = None,
    publish: bool = True,
) -> str | None:
    """Track an accepted WebUI turn while it waits for AgentLoop admission."""
    if websocket_turn_reserved(chat_id):
        return None
    owner = uuid4().hex
    _WEBSOCKET_ACTIVE_TURNS.setdefault(chat_id, {})[owner] = _WebsocketTurn(
        started_at=time.time(),
        turn_id=turn_id,
        workspace_scope=dict(workspace_scope) if workspace_scope is not None else None,
    )
    if publish:
        _sync_websocket_turn_projection(chat_id)
    return owner


def bind_queued_websocket_turn_continuation(
    chat_id: str,
    owner: str,
    reference: WorkspaceAccessContinuationReference,
) -> bool:
    """Bind one private continuation capability to its queued lifecycle owner."""
    from kohaku.session.workspace_access_continuation import (
        is_workspace_access_continuation_reference,
    )

    if not is_workspace_access_continuation_reference(reference):
        return False
    turns = _WEBSOCKET_ACTIVE_TURNS.get(chat_id)
    if turns is None:
        return False
    turn = turns.get(owner)
    if (
        turn is None
        or turn.turn_id != reference.turn_id
        or turn.continuation_reference is not None
        or turn.continuation_admitted
    ):
        return False
    turns[owner] = replace(turn, continuation_reference=reference)
    return True


def queued_websocket_turn_matches_continuation(
    chat_id: str,
    owner: str,
    reference: WorkspaceAccessContinuationReference,
) -> bool:
    """Check exact private capability identity while the owner remains queued."""
    turn = _WEBSOCKET_ACTIVE_TURNS.get(chat_id, {}).get(owner)
    return (
        turn is not None
        and turn.turn_id == reference.turn_id
        and turn.continuation_reference is reference
        and not turn.continuation_admitted
    )


def mark_websocket_turn_continuation_admitted(
    chat_id: str,
    owner: str,
    reference: WorkspaceAccessContinuationReference,
) -> bool:
    """Keep admitted continuations protected from duplicate-rejection cleanup."""
    turn = _WEBSOCKET_ACTIVE_TURNS.get(chat_id, {}).get(owner)
    if turn is None or turn.continuation_reference is not reference:
        return False
    if turn.continuation_admitted:
        return True
    turns = _WEBSOCKET_ACTIVE_TURNS[chat_id]
    turns[owner] = replace(turn, continuation_admitted=True)
    return True


def clear_queued_websocket_turn_continuation(
    chat_id: str,
    owner: str,
    reference: WorkspaceAccessContinuationReference,
) -> bool:
    """Release only the exact still-queued private continuation reservation."""
    from kohaku.session.workspace_access_continuation import (
        is_workspace_access_continuation_reference,
    )

    if not is_workspace_access_continuation_reference(reference):
        return False
    turns = _WEBSOCKET_ACTIVE_TURNS.get(chat_id)
    if turns is None:
        return False
    turn = turns.get(owner)
    if (
        turn is None
        or turn.continuation_reference is not reference
        or turn.continuation_admitted
        or turn.transcript_persistence_failed
    ):
        return False
    turns.pop(owner)
    _sync_websocket_turn_projection(chat_id)
    return True


def websocket_turn_owner_is_registered(
    chat_id: str,
    owner: str,
    turn_id: str | None,
) -> bool:
    """Return whether websocket ingress registered this owner for the turn."""
    turn = _WEBSOCKET_ACTIVE_TURNS.get(chat_id, {}).get(owner)
    return turn is not None and turn.turn_id == turn_id


def websocket_turn_transcript_persistence_failed(
    chat_id: str,
    owner: str | None = None,
) -> bool:
    """Return whether one active owner has an incomplete canonical transcript."""
    turns = _WEBSOCKET_ACTIVE_TURNS.get(chat_id)
    if not turns:
        return False
    selected_owner = owner or next(reversed(turns))
    turn = turns.get(selected_owner)
    return turn.transcript_persistence_failed if turn is not None else False


def mark_websocket_turn_transcript_persistence_failed(
    chat_id: str,
    owner: str | None,
) -> bool:
    """Keep a turn active when any canonical display event could not be written."""
    if not owner:
        return False
    turns = _WEBSOCKET_ACTIVE_TURNS.get(chat_id)
    if turns is None or owner not in turns:
        return False
    turns[owner] = replace(turns[owner], transcript_persistence_failed=True)
    return True


def clear_websocket_turn_if_current(
    chat_id: str,
    owner: str | None,
    *,
    preserve_persistence_failure: bool = False,
) -> bool:
    """Clear one lifecycle owner without disturbing concurrent turns for the chat."""
    if not owner:
        return False
    turns = _WEBSOCKET_ACTIVE_TURNS.get(chat_id)
    if turns is not None:
        if owner not in turns:
            return False
        if preserve_persistence_failure and turns[owner].transcript_persistence_failed:
            return False
        turns.pop(owner)
        _sync_websocket_turn_projection(chat_id)
        return True

    # Compatibility for callers/tests that populated the legacy projection
    # directly before the multi-owner registry existed.
    if (
        chat_id in _WEBSOCKET_TURN_WALL_STARTED_AT
        and _WEBSOCKET_TURN_OWNERS.get(chat_id) == owner
    ):
        _WEBSOCKET_TURN_WALL_STARTED_AT.pop(chat_id, None)
        _WEBSOCKET_TURN_IDS.pop(chat_id, None)
        _WEBSOCKET_TURN_OWNERS.pop(chat_id, None)
        return True
    return False


def clear_websocket_turns(chat_id: str) -> None:
    """Forget every in-process turn projection for a discarded chat."""
    _WEBSOCKET_ACTIVE_TURNS.pop(chat_id, None)
    _WEBSOCKET_TURN_STOPPING.discard(chat_id)
    _sync_websocket_turn_projection(chat_id)


async def publish_turn_run_status(
    bus: MessageBus,
    msg: InboundMessage,
    status: str,
    *,
    started_at: float | None = None,
) -> None:
    """Notify WebSocket clients while a user turn is executing (timing strip)."""
    if msg.channel != "websocket":
        return
    cid = str(msg.chat_id)
    started_at_event: float | None = None
    if status == "stopping":
        mark_websocket_turn_stopping(cid, True)
    elif status in {"running", "interrupted", "idle"}:
        mark_websocket_turn_stopping(cid, False)
    if status == "running":
        if isinstance(started_at, int | float) and started_at > 0:
            t0 = float(started_at)
        else:
            t0 = time.time()
        started_at_event = t0
        owner = msg.metadata.get(WEBSOCKET_TURN_OWNER_METADATA_KEY)
        if not isinstance(owner, str) or not owner:
            owner = uuid4().hex
            msg.metadata[WEBSOCKET_TURN_OWNER_METADATA_KEY] = owner
        turn_id = msg.metadata.get(WEBUI_TURN_METADATA_KEY)
        current_turn_id = turn_id if isinstance(turn_id, str) and turn_id else None
        turns = _WEBSOCKET_ACTIVE_TURNS.setdefault(cid, {})
        # Re-registration makes this owner the latest projection.
        existing = turns.pop(owner, None)
        turns[owner] = (
            replace(existing, started_at=t0, turn_id=current_turn_id)
            if existing is not None
            else _WebsocketTurn(started_at=t0, turn_id=current_turn_id)
        )
        _sync_websocket_turn_projection(cid)
    await bus.publish_outbound(
        outbound_message_for_event(
            channel=msg.channel,
            chat_id=cid,
            event=GoalStatusEvent(status=status, started_at=started_at_event),
            metadata=msg.metadata,
        ),
    )

@dataclass(frozen=True)
class WebuiTurnRoutePolicy:
    """Expose independently dispatched agent turns to WebUI sessions."""

    sessions: SessionManager

    def __call__(
        self,
        msg: InboundMessage,
        session_key: str,
        route: TurnRoute,
    ) -> TurnRoute:
        """Make an independently dispatched agent turn visible in WebUI."""
        routed = route
        internal_user_input = msg.channel == "system" and msg.is_user_input
        if (
            (
                (
                    msg.channel == "system"
                    and msg.sender_id == "subagent"
                    and msg.metadata.get("injected_event") == "subagent_result"
                )
                or internal_user_input
            )
            and route.channel == "websocket"
        ):
            session = self.sessions.get_or_create(session_key)
            if session.metadata.get(WEBUI_SESSION_METADATA_KEY) is True:
                metadata = dict(route.metadata)
                turn_prefix = "session-input" if internal_user_input else "subagent"
                metadata.update({
                    WEBUI_SESSION_METADATA_KEY: True,
                    "_wants_stream": True,
                    WEBUI_TURN_METADATA_KEY: f"{turn_prefix}:{uuid4().hex}",
                })
                routed = replace(route, metadata=metadata, publish_lifecycle=True)

        if routed.channel == "websocket" and routed.publish_lifecycle:
            metadata = dict(routed.metadata)
            turn_id = metadata.get(WEBUI_TURN_METADATA_KEY)
            current_turn_id = turn_id if isinstance(turn_id, str) and turn_id else None
            queued_owner = metadata.get(WEBSOCKET_TURN_OWNER_METADATA_KEY)
            owner = (
                queued_owner
                if (
                    msg.channel == "websocket"
                    and isinstance(queued_owner, str)
                    and websocket_turn_owner_is_registered(
                        str(msg.chat_id),
                        queued_owner,
                        current_turn_id,
                    )
                )
                else uuid4().hex
            )
            metadata[WEBSOCKET_TURN_OWNER_METADATA_KEY] = owner
            routed = replace(routed, metadata=metadata)
            # Direct websocket turns publish their final idle transition from
            # the original input message. Carry the same server-owned identity
            # there, overwriting any untrusted client-supplied value.
            if msg.channel == "websocket":
                msg.metadata[WEBSOCKET_TURN_OWNER_METADATA_KEY] = owner

        return routed


def build_webui_fallback_model_observer(bus: MessageBus) -> FallbackModelObserver:
    """Translate provider fallback choices into chat-scoped WebUI events."""

    async def _publish(model: str) -> None:
        context = current_request_context()
        if context is None or context.channel != "websocket":
            return
        chat_id = str(context.chat_id or "").strip()
        if not chat_id:
            return
        await bus.publish_outbound(
            outbound_message_for_event(
                channel=context.channel,
                chat_id=chat_id,
                event=TurnModelUpdatedEvent(
                    model=model,
                    model_preset=(
                        context.runtime.model_preset
                        if context.runtime is not None
                        else None
                    ),
                    fallback=True,
                ),
                metadata=context.metadata,
            )
        )

    return _publish


@dataclass
class WebuiTurnCoordinator:
    """Translate generic runtime events into WebUI/WebSocket wire messages."""

    bus: MessageBus
    sessions: SessionManager
    schedule_background: Callable[[Awaitable[None]], None]
    recovery: RecoveryCoordinator | None = None
    def subscribe(self) -> Callable[[], None]:
        """Subscribe this coordinator to runtime events."""
        unsubscribe = [
            self.bus.subscribe(
                self._handle_user_input_accepted,
                UserInputAccepted,
            ),
            self.bus.subscribe(
                self._handle_injection_committed,
                InjectionCommitted,
            ),
            self.bus.subscribe(
                self._handle_session_turn_started,
                SessionTurnStarted,
            ),
            self.bus.subscribe(
                self._handle_user_input_committed,
                UserInputCommitted,
            ),
            self.bus.subscribe(
                self._handle_run_status_changed,
                TurnRunStatusChanged,
            ),
            self.bus.subscribe(
                self._handle_turn_runtime_admitted,
                TurnRuntimeAdmitted,
            ),
            self.bus.subscribe(
                self._handle_turn_completed_event,
                TurnCompleted,
            ),
            self.bus.subscribe(
                self._handle_goal_state_changed,
                GoalStateChanged,
            ),
            self.bus.subscribe(self._handle_process_state_changed, ProcessStateChanged),
            self.bus.subscribe(
                self._handle_runtime_model_changed,
                RuntimeModelChanged,
            ),
        ]

        def _unsubscribe() -> None:
            for fn in reversed(unsubscribe):
                fn()

        return _unsubscribe

    @contextmanager
    def connected(self) -> Generator[None, None, None]:
        """Keep connections alive through shutdown, then release the coordinator."""
        disconnect = self.subscribe()
        try:
            yield
        finally:
            disconnect()

    @staticmethod
    def _ctx_msg(ctx: RuntimeEventContext) -> InboundMessage:
        return InboundMessage(
            channel=ctx.channel,
            sender_id="runtime",
            chat_id=ctx.chat_id,
            content="",
            metadata=dict(ctx.metadata or {}),
            session_key_override=ctx.session_key,
        )

    @staticmethod
    def _is_websocket_event(ctx: RuntimeEventContext) -> bool:
        return ctx.channel == "websocket"

    async def _handle_user_input_accepted(self, event: UserInputAccepted) -> None:
        envelope = session_message_envelope(event.context.metadata)
        session_key = event.context.session_key
        if (
            event.context.channel != "system"
            or envelope is None
            or envelope["target_session_key"] != session_key
            or not is_webui_session_key(session_key)
        ):
            return
        if self.sessions.has_managed_authority:
            # Managed canonical sessions archive cross-session input only after
            # canonical append; absent/deleted sessions must never receive rows.
            try:
                resolved = self.sessions.resolve_session_mode(session_key)
            except Exception:
                return
            if resolved.state != "active" or resolved.mode != "legacy":
                return
        persisted = self.sessions.read_session_metadata(session_key)
        metadata_value: object = persisted.get("metadata") if persisted is not None else None
        metadata = (
            cast(dict[str, Any], metadata_value)
            if isinstance(metadata_value, dict)
            else None
        )
        if metadata is None or metadata.get(WEBUI_SESSION_METADATA_KEY) is not True:
            return
        public_metadata = _session_message_public_metadata(envelope)
        try:
            append_session_message_input(
                session_key,
                content=event.content,
                created_at_ms=envelope["created_at_ms"],
                session_message=public_metadata,
            )
        except (OSError, TypeError, ValueError):
            logger.warning(
                "Failed to persist session input {}",
                envelope["message_id"],
                exc_info=True,
            )
        await self.bus.publish_outbound(outbound_message_for_event(
            channel="websocket",
            chat_id=session_key.split(":", 1)[1],
            event=UserInputEvent(
                content=event.content,
                created_at_ms=envelope["created_at_ms"],
                provenance={"session_message": public_metadata},
            ),
        ))

    async def _publish_committed_session_message(
        self,
        event: UserInputCommitted | InjectionCommitted,
    ) -> None:
        """Archive and broadcast a cross-session input only after canonical commit."""
        if event.input is None:
            return
        envelope = session_message_envelope(event.context.metadata)
        session_key = event.context.session_key
        source = event.context.metadata.get(WEBUI_DISPLAY_SOURCE_KEY)
        if (
            event.context.channel != "system"
            or envelope is None
            or envelope["target_session_key"] != session_key
            or not is_webui_session_key(session_key)
            or not isinstance(source, SourceState)
            or source.session_key != session_key
        ):
            return
        if self.sessions.has_managed_authority:
            saved = self.sessions.read_saved_source_metadata(session_key)
            if saved is None or not saved.webui or not saved.state.same_origin(source):
                return
        else:
            persisted = self.sessions.read_session_metadata(session_key)
            metadata_value: object = persisted.get("metadata") if persisted is not None else None
            if (
                not isinstance(metadata_value, dict)
                or cast(dict[str, Any], metadata_value).get(WEBUI_SESSION_METADATA_KEY) is not True
            ):
                return
        public_metadata = _session_message_public_metadata(envelope)
        outbound_metadata: dict[str, Any] = {WEBUI_DISPLAY_SOURCE_KEY: source}
        owner = event.context.metadata.get(WEBSOCKET_TURN_OWNER_METADATA_KEY)
        if isinstance(owner, str) and owner:
            outbound_metadata[WEBSOCKET_TURN_OWNER_METADATA_KEY] = owner
            outbound_metadata[WEBUI_SESSION_METADATA_KEY] = True
        await self.bus.publish_outbound(outbound_message_for_event(
            channel="websocket",
            chat_id=session_key.split(":", 1)[1],
            event=UserInputEvent(
                content=event.input.content,
                created_at_ms=envelope["created_at_ms"],
                provenance={"session_message": public_metadata},
                input=event.input,
            ),
            metadata=outbound_metadata,
        ))

    async def _publish_home_input(self, event: InjectionCommitted | UserInputCommitted) -> None:
        source = event.context.metadata.get(WEBUI_DISPLAY_SOURCE_KEY)
        if (not event.input or not isinstance(source, SourceState)
                or source.session_key != event.context.session_key):
            return
        saved = self.sessions.read_saved_source_metadata(source.session_key)
        if not saved or not saved.webui or not source.same_origin(saved.state):
            return
        await self.bus.publish_outbound(outbound_message_for_event(
            channel="websocket", chat_id=event.context.chat_id,
            event=UserInputEvent(
                content=event.input.content, created_at_ms=event.input.created_at_ms,
                provenance={"home_prompt_id": event.input.event_id}, input=event.input,
            ),
            metadata=dict(event.context.metadata),
        ))

    async def _handle_injection_committed(self, event: InjectionCommitted) -> None:
        """Publish the owner receipt for guidance committed into a running turn."""
        if event.context.channel == "system":
            await self._publish_committed_session_message(event)
            return
        if not self._is_websocket_event(event.context):
            return
        if event.context.metadata.get("_home_dispatch"):
            await self._publish_home_input(event)
            return
        metadata = event.context.metadata
        turn_id = metadata.get(WEBUI_TURN_METADATA_KEY)
        if not isinstance(turn_id, str) or not turn_id:
            return
        session = self.sessions.get_or_create(event.context.session_key)
        await self.bus.publish_outbound(
            outbound_message_for_event(
                channel=event.context.channel,
                chat_id=event.context.chat_id,
                event=MessageAdmittedEvent(
                    turn_id=turn_id,
                    attempt_id=turn_id,
                    session_key=event.context.session_key,
                    session_incarnation=session.incarnation,
                    active_turn_id=websocket_turn_id(event.context.chat_id),
                    starts_turn=False,
                    input=event.input,
                ),
                metadata=dict(metadata),
            )
        )

    async def _handle_session_turn_started(self, event: SessionTurnStarted) -> None:
        if not self._is_websocket_event(event.context):
            return
        session = self.sessions.get_or_create(event.context.session_key)
        mark_webui_session(session, event.context.metadata)

    async def _handle_user_input_committed(self, event: UserInputCommitted) -> None:
        """Publish an admission receipt only after a named browser input was appended."""
        if event.context.channel == "system":
            await self._publish_committed_session_message(event)
            return
        if not self._is_websocket_event(event.context):
            return
        if event.context.metadata.get("_home_dispatch"):
            await self._publish_home_input(event)
            return
        raw_turn_id = event.context.metadata.get(WEBUI_TURN_METADATA_KEY)
        turn_id = raw_turn_id if isinstance(raw_turn_id, str) and raw_turn_id else None
        if event.context.metadata.get(WEBUI_SESSION_METADATA_KEY) is not True or turn_id is None:
            return
        session = self.sessions.get_or_create(event.context.session_key)
        active_turn_id = websocket_turn_id(event.context.chat_id)
        await self.bus.publish_outbound(
            outbound_message_for_event(
                channel=event.context.channel,
                chat_id=event.context.chat_id,
                event=MessageAdmittedEvent(
                    turn_id=turn_id,
                    attempt_id=turn_id,
                    session_key=event.context.session_key,
                    session_incarnation=session.incarnation,
                    active_turn_id=active_turn_id,
                    input_attempt_proof=event.input_attempt_proof,
                    input=event.input,
                    starts_turn=(
                        not event.joined and event.context.metadata.get(WEBUI_REQUEST_INTENT_METADATA_KEY)
                        != "steer"
                    ),
                ),
                metadata=event.context.metadata,
            )
        )

    async def _handle_run_status_changed(self, event: TurnRunStatusChanged) -> None:
        if not self._is_websocket_event(event.context):
            return
        await publish_turn_run_status(
            self.bus,
            self._ctx_msg(event.context),
            event.status,
            started_at=event.started_at,
        )

    async def _handle_turn_runtime_admitted(self, event: TurnRuntimeAdmitted) -> None:
        if not self._is_websocket_event(event.context):
            return
        await self.bus.publish_outbound(
            outbound_message_for_event(
                channel=event.context.channel,
                chat_id=event.context.chat_id,
                event=TurnModelUpdatedEvent(
                    model=event.runtime.model,
                    model_preset=event.runtime.model_preset,
                    context_window_tokens=event.runtime.context_window_tokens,
                ),
                metadata=event.context.metadata,
            )
        )

    async def _handle_turn_completed_event(self, event: TurnCompleted) -> None:
        if not self._is_websocket_event(event.context):
            return
        msg = self._ctx_msg(event.context)
        await self.handle_turn_end(
            msg,
            session_key=event.context.session_key,
            latency_ms=event.latency_ms,
            usage=event.usage,
            round_usages=event.round_usages,
            context_usage=event.context_usage,
            context_window_tokens=(
                event.runtime.context_window_tokens if event.runtime is not None else None
            ),
            outcome=event.outcome,
            failure_kind=event.failure_kind,
            failure_error_kind=event.failure_error_kind,
            failure_attempts=event.failure_attempts,
            failure_message=event.failure_message,
        )
        if self.recovery is not None:
            await self.recovery.turn_completed(event.context.session_key)
        self._schedule_title_update_from_event(event)

    async def _handle_goal_state_changed(self, event: GoalStateChanged) -> None:
        if not self._is_websocket_event(event.context):
            return
        cid = str(event.context.chat_id or "").strip()
        if not cid:
            return
        await self.bus.publish_outbound(
            outbound_message_for_event(
                channel=event.context.channel,
                chat_id=cid,
                event=GoalStateSyncEvent(
                    goal_state=goal_state_ws_blob(event.session_metadata),
                ),
                metadata=event.context.metadata,
            ),
        )

    async def _handle_runtime_model_changed(self, event: RuntimeModelChanged) -> None:
        await self.bus.publish_outbound(
            outbound_message_for_event(
                channel="websocket",
                chat_id="*",
                event=RuntimeModelUpdatedEvent(
                    model=event.model,
                    model_preset=event.model_preset,
                ),
            )
        )

    async def _handle_process_state_changed(self, event: ProcessStateChanged) -> None:
        ctx = event.context
        if (not self._is_websocket_event(ctx) or not ctx.chat_id
                or ctx.session_key != f"websocket:{ctx.chat_id}"
                or event.process.session_key != ctx.session_key):
            return
        await self.bus.publish_event(
            ProcessStateEvent(process_payload(event.process)),
            channel="websocket",
            chat_id=ctx.chat_id,
        )

    async def handle_turn_end(
        self,
        msg: InboundMessage,
        *,
        session_key: str,
        latency_ms: int | None,
        usage: LLMUsage | None = None,
        round_usages: tuple[LLMUsage, ...] = (),
        context_usage: ContextUsageSnapshot | None = None,
        context_window_tokens: int | None = None,
        outcome: str = "completed",
        failure_kind: str | None = None,
        failure_error_kind: str | None = None,
        failure_attempts: int | None = None,
        failure_message: str | None = None,
    ) -> None:
        if msg.channel != "websocket":
            return

        session = self.sessions.get_or_create(session_key)
        await self.bus.publish_outbound(
            outbound_message_for_event(
                channel=msg.channel,
                chat_id=msg.chat_id,
                event=TurnEndEvent(
                    latency_ms=latency_ms,
                    goal_state=goal_state_ws_blob(session.metadata),
                    usage=usage,
                    round_usages=round_usages,
                    context_usage=context_usage,
                    context_window_tokens=context_window_tokens,
                    outcome=outcome,
                    failure_kind=failure_kind,
                    failure_error_kind=failure_error_kind,
                    failure_attempts=failure_attempts,
                    failure_message=failure_message or (
                        CONTEXT_BUDGET_ERROR_MESSAGE
                        if failure_kind == "model" and failure_error_kind == "context_length"
                        else "Model provider request failed. Check the provider configuration or "
                        "service status, then try again."
                        if failure_kind == "model"
                        else "This turn failed and has ended."
                        if outcome == "failed"
                        else None
                    ),
                ),
                metadata=msg.metadata,
            )
        )

    def _schedule_title_update_from_event(self, event: TurnCompleted) -> None:
        title_context = _validated_llm_runtime(event.runtime)
        if (
            event.outcome != "completed"
            or event.context.metadata.get("webui") is not True
            or title_context is None
        ):
            return

        async def _generate_title_and_notify(
            title_llm: LLMRuntime = title_context,
        ) -> None:
            generated = await maybe_generate_webui_title_after_turn(
                channel=event.context.channel,
                chat_id=event.context.chat_id,
                metadata=event.context.metadata,
                sessions=self.sessions,
                session_key=event.context.session_key,
                provider=title_llm.provider,
                model=title_llm.model,
                runtime=title_llm,
            )
            if generated:
                await self._publish_session_metadata_updated(
                    channel=event.context.channel,
                    chat_id=event.context.chat_id,
                    metadata=event.context.metadata,
                )

        self.schedule_background(_generate_title_and_notify())

    async def _publish_session_metadata_updated(
        self,
        *,
        channel: str,
        chat_id: str,
        metadata: dict[str, Any],
    ) -> None:
        await self.bus.publish_outbound(
            outbound_message_for_event(
                channel=channel,
                chat_id=chat_id,
                event=SessionUpdatedEvent(scope="metadata"),
                metadata=metadata,
            )
        )
