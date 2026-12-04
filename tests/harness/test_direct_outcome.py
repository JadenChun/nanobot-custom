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
