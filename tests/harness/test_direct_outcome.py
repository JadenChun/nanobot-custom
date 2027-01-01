"""Budget exhaustion reaches the parent as a resumable stop, not as a failure."""

from kohaku.agent.delegation import _budget_continuations
from kohaku.harness.backend import ExternalTurnOutcome, SessionHarnessBinding
from kohaku.harness.direct import _STOP_REASONS, _outcome_content

_BINDING = SessionHarnessBinding("external", "claude_sdk", "sdk-1", None, 3)


def _outcome(status, **kwargs) -> ExternalTurnOutcome:
    return ExternalTurnOutcome(_BINDING, kwargs.pop("content", ""), status, **kwargs)


def test_exhausted_outcome_shows_reason_and_handoff_and_maps_to_max_iterations():
    outcome = _outcome(
        "exhausted", content="partial stream", error="Claude Code reached its turn budget.",
        handoff="Done: a.py. Next: run tests.",
    )
    assert _outcome_content(outcome) == (
        "Claude Code reached its turn budget.\n\nDone: a.py. Next: run tests."
    )
    assert _STOP_REASONS["exhausted"] == "max_iterations"


def test_exhausted_outcome_without_handoff_keeps_streamed_text():
    outcome = _outcome("exhausted", content="partial stream", error=None)
    assert _outcome_content(outcome) == (
        "The external harness reached its turn budget.\n\npartial stream"
    )


def test_failed_outcome_keeps_the_error_visible_next_to_partial_text():
    outcome = _outcome("failed", content="partial", error="Claude Code reported a turn error.")
    assert _outcome_content(outcome) == "Error: Claude Code reported a turn error.\n\npartial"
    assert _outcome_content(_outcome("failed", error=None)) == "Error: The external harness failed."


def test_completed_outcome_is_unchanged():
    assert _outcome_content(_outcome("completed", content="report")) == "report"


def test_role_continuation_defaults_and_recorded_values():
    assert _budget_continuations("worker") == 4
    assert _budget_continuations("crawler") == 0
    assert _budget_continuations("worker", 1) == 1
    # Corrupt or out-of-range recorded values fall back to the role default.
    assert _budget_continuations("worker", 99) == 4
    assert _budget_continuations("worker", True) == 4


async def test_prepare_outbound_handles_none_final_content_on_user_turn():
    from types import SimpleNamespace

    from kohaku.agent.loop import AgentLoop, TurnContext, TurnKind
    from kohaku.bus.events import InboundMessage
    from kohaku.utils.runtime import EMPTY_FINAL_RESPONSE_MESSAGE

    msg = InboundMessage(channel="websocket", sender_id="u1", chat_id="c1", content="hi")
    recorded: list[tuple[str, object, object]] = []
    delivery = SimpleNamespace(
        delivery_message=msg,
        record_stop_reason=lambda stop_reason, **kwargs: recorded.append((stop_reason, kwargs, None)),
    )
    session = SimpleNamespace(policy=SimpleNamespace(log_content=True))
    ctx = TurnContext(
        msg=msg,
        session_key="websocket:c1",
        turn_id="t1",
        runtime=SimpleNamespace(),  # type: ignore[arg-type]
        kind=TurnKind.USER,
        delivery=delivery,  # type: ignore[arg-type]
        session=session,  # type: ignore[arg-type]
        final_content=None,
        stop_reason="completed",
    )
    loop = AgentLoop.__new__(AgentLoop)
    await loop._prepare_outbound(ctx)
    assert ctx.outbound is not None
    assert ctx.outbound.content == EMPTY_FINAL_RESPONSE_MESSAGE
    assert ctx.final_content == EMPTY_FINAL_RESPONSE_MESSAGE
    assert recorded and recorded[0][0] == "completed"
