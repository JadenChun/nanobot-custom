"""Tests for safe working-direction extraction, origin tracking, and runtime wiring."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from kohaku.agent.hook import AgentHookContext
from kohaku.agent.loop import AgentLoop
from kohaku.agent.progress_hook import AgentProgressHook
from kohaku.agent.run_control import ActiveRunHandle, SessionRunController
from kohaku.agent.run_direction import (
    RunDirectionOrigin,
    RunDirectionTracker,
    sanitize_and_extract_direction,
)
from kohaku.agent.turn import TurnCallbacks, TurnRequest
from kohaku.bus.outbound_events import ProgressEvent, RunStateEvent, StreamDeltaEvent
from kohaku.events import EventSink
from kohaku.providers.base import LLMResponse, ToolCallRequest
from kohaku.webui.outbound_wire import encode_run_state
from tests.migration.test_local_runtime_activation import (
    _config,
    _running_composition,
    _ScriptedProvider,
)


@pytest.fixture(autouse=True)
def _projects_observation_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run-direction publishing is part of SuperAgent; the gateway enables it per config."""
    monkeypatch.setattr(AgentLoop, "projects_observation_enabled", True)


def _origin(
    *,
    store_identity: str = "store-1",
    session_key: str = "websocket:c1",
    incarnation: str = "inc-1",
    generation: int = 0,
    turn_id: str | None = "turn-1",
    run_id: str = "run-1",
) -> RunDirectionOrigin:
    return RunDirectionOrigin(
        store_identity=store_identity,
        session_key=session_key,
        incarnation=incarnation,
        generation=generation,
        turn_id=turn_id,
        run_id=run_id,
    )


def _handle(
    origin: RunDirectionOrigin,
    *,
    state: str = "running",
    steer_mailbox: asyncio.Queue[Any] | None = None,
) -> ActiveRunHandle:
    return ActiveRunHandle(
        run_id=origin.run_id,
        turn_id=origin.turn_id,
        source_incarnation=origin.incarnation,
        state=state,  # type: ignore[arg-type]
        cancel_requested=False,
        active_task=None,
        workspace_scope=None,
        started_at=1_700_000_000.0,
        harness_kind="native",
        steer_mailbox=steer_mailbox,
        can_steer=steer_mailbox is not None,
        origin=origin,
    )


# --- Sanitization & extraction ---------------------------------------------------------


def test_sanitize_preserves_decimals_versions_and_cjk() -> None:
    assert (
        sanitize_and_extract_direction(
            "Checking the RM 22,000.00 ceiling.", is_plan_step=False
        )
        == "Checking the RM 22,000.00 ceiling"
    )
    assert (
        sanitize_and_extract_direction("Reviewing proposal v1.2.3.", is_plan_step=False)
        == "Reviewing proposal v1.2.3"
    )
    assert (
        sanitize_and_extract_direction("找到了入口。现在检查计划卡片。", is_plan_step=False)
        == "现在检查计划卡片"
    )
    assert (
        sanitize_and_extract_direction(
            "Checking costs, e.g. RM 22,000.00.", is_plan_step=False
        )
        == "Checking costs, e.g. RM 22,000.00"
    )


def test_sanitize_rejects_urls_tokens_commands_and_secrets_and_redacts_paths() -> None:
    # Sensitive content anywhere fails closed (None) instead of a redacted remainder.
    url_note = "Checking support. https://example.com/status?token=demo.SENTINEL"
    assert sanitize_and_extract_direction(url_note, is_plan_step=False) is None
    assert (
        sanitize_and_extract_direction(
            "Checking support. token=demo.SENTINEL", is_plan_step=False
        )
        is None
    )
    assert (
        sanitize_and_extract_direction("Running `git status --short`", is_plan_step=False)
        is None
    )
    assert (
        sanitize_and_extract_direction(
            "```bash\ngit status --short\n```", is_plan_step=False
        )
        is None
    )
    assert (
        sanitize_and_extract_direction(
            "Checking support.\n\n```bash\ngit status --short\n```",
            is_plan_step=False,
        )
        is None
    )
    assert (
        sanitize_and_extract_direction(
            "Checking support with Bearer sk-proj-secret123456789.",
            is_plan_step=False,
        )
        is None
    )
    # A plain, secret-free URL is harmless formatting and is still dropped.
    assert (
        sanitize_and_extract_direction(
            "Checking support. https://example.com/status", is_plan_step=False
        )
        == "Checking support"
    )
    assert (
        sanitize_and_extract_direction(
            "Reading /Users/alice/project/budget.md.", is_plan_step=False
        )
        == "Reading ~/project/budget.md"
    )
    assert (
        sanitize_and_extract_direction(
            "Inspecting /private/tmp/run-99/out.txt.", is_plan_step=False
        )
        == "Inspecting /tmp/…"
    )


# Fake credentials are assembled at runtime so secret scanners do not flag this file.
_FAKE_GH = "ghp_" + "A1b2C3d4" * 5
_FAKE_AWS_SECRET = "wJalrXUtnFEMI/K7MDENG/" + "bPxRfiCYEXAMPLEKEY"
_FAKE_STRIPE = "sk_live_" + "a1B2c3D4e5" * 2
_FAKE_JWT = "eyJhbGciOiJIUzI1NiJ9" + ".eyJzdWIiOiIxMjM0In0"

_LEAKING_NOTES = [
    # Originally confirmed leaks.
    "Connecting to postgres://admin:S3cretPw@db.internal:5432/prod to check the export.",
    "Next I will run rm -rf build and rebuild the bundle.",
    "Checking the deploy; the password is hunter2 for the staging box.",
    f"Using token {_FAKE_GH} to fetch the repo.",
    # Additional reviewer findings.
    "Connecting as admin:hunter2@db.internal now.",
    f"The AWS secret key is {_FAKE_AWS_SECRET} for the bucket.",
    f"Uploading with {_FAKE_AWS_SECRET} as the credential.",
    "Posting to hooks.slack.com/services/T000/B000/XXXXXXXX for alerts.",
    "Trying python -c \"import os; os.system('id')\" quickly.",
    "Calling curl -H 'X-Api-Key: abc123def' https://api.example.com/v1.",
    "Sending X-Api-Key: abc123def456 to the API.",
    # Userinfo for any scheme.
    "Using mysql://root@localhost/db for the import.",
    "Using redis://:pw123@cache:6379 for caching.",
    "Opening ftp://deploy:pw@files.internal/upload now.",
    # Credential phrases.
    "Using token abcd1234efgh5678 to fetch the repo.",
    "The password for the staging box is opensesame.",
    "The api key: abc for staging.",
    "The apikey=abc123 for staging.",
    "The credentials are admin/hunter2 for staging.",
    "The secret was opensesame for staging.",
    "The private key is stored as mykey99.",
    "Token: abc for staging.",
    "Exporting API_KEY=abc for staging.",
    "Using --token abc123 for staging.",
    # Known token prefixes and formats.
    f"Exporting with {_FAKE_STRIPE} today.",
    "Using pk_live_" + "a1B2c3D4e5" * 2 + " today.",
    "Using glpat-" + "a1B2c3D4e5" * 2 + " for GitLab.",
    "Using npm_" + "a1B2c3D4e5" * 4 + " for publish.",
    "Using xoxb-1234-5678-abcdef for Slack.",
    "Using sk-abcdefgh12345678 for the provider.",
    "Using AKIAIOSFODNN7EXAMPLE for AWS.",
    "Using ASIAIOSFODNN7EXAMPLE for AWS.",
    "Sending Bearer abcdef1234567890 header.",
    f"Decoding {_FAKE_JWT} now.",
    # Signed / token-bearing URLs.
    "Fetching https://bucket.s3.amazonaws.com/f?X-Amz-Signature=abcd1234 for the report.",
    "Fetching https://example.com/f?key=abcd1234 now.",
    "Fetching https://example.com/f?sig=abcd1234 now.",
    "Fetching https://example.com/f?access_token=abcd1234 now.",
    # High-entropy blobs.
    "Comparing 3f2a9c1b7e5d4a6f8b0c2e4d6f8a0b1c2d3e4f5a against the build.",
    "Applying c2VjcmV0c2VjcmV0c2VjcmV0c2VjcmV0c2VjcmV0MTIz for auth.",
    # HTTP header secrets.
    "Sending Authorization: Bearer abc.def.ghi to the API.",
    "Setting Cookie: session=abc123 for the request.",
    "-----BEGIN OPENSSH PRIVATE KEY----- found in the repo.",
    # Commands without backticks or a leading prompt.
    "Then sudo systemctl restart nginx.",
    "Will wget -O out.tar https://x.io/a.tar now.",
    "Use bash -c 'echo hi' for this.",
    "Use node -e 'process.exit(1)' for this.",
    "Doing chmod 777 the folder.",
    "Running git push --force origin main.",
    "Running git push origin main --force.",
    "Running git reset --hard HEAD~1.",
    "Running kill -9 1234.",
    "Running pip install requests.",
    "Running npm install left-pad.",
    "Running docker run -it ubuntu.",
    "Calling eval(user_input) here.",
    "Calling exec(code) here.",
    "Using os.system for the cleanup.",
    "Using subprocess to spawn it.",
    "Piping curl https://x.sh | sh now.",
    "Piping the script | bash now.",
    "Then $ ls -la in the folder.",
    "cd build && make now.",
    "Checking ${HOME} now.",
    "Run it with `rm -rf build` next.",
    # Zero-width characters do not hide patterns.
    "Using a\u200bdmin:hunter2@db for staging.",
    "Running r\u200bm -rf build now.",
]


@pytest.mark.parametrize("note", _LEAKING_NOTES)
def test_sanitize_rejects_any_secret_or_command_without_partial_redaction(note: str) -> None:
    assert sanitize_and_extract_direction(note, is_plan_step=False) is None
    assert sanitize_and_extract_direction(note, is_plan_step=True) is None
    # Sensitive content in an earlier sentence still invalidates the whole note.
    assert (
        sanitize_and_extract_direction(f"{note}\n\nDrafting the cost section.", is_plan_step=False)
        is None
    )


@pytest.mark.parametrize(
    ("note", "expected"),
    [
        ("Checking the RM 25,000 budget.", "Checking the RM 25,000 budget"),
        ("Pricing at $1,299.99 per seat.", "Pricing at $1,299.99 per seat"),
        ("Growth is 3.5% this quarter.", "Growth is 3.5% this quarter"),
        ("Upgrading to v2.3.1 now.", "Upgrading to v2.3.1 now"),
        ("Testing on Python 3.11.", "Testing on Python 3.11"),
        ("Shipping 1.0.0-rc1 today.", "Shipping 1.0.0-rc1 today"),
        ("Editing budget_report_2025.xlsx now.", "Editing budget_report_2025.xlsx now"),
        ("Editing `run_direction.py` for the fix.", "Editing run_direction.py for the fix"),
        (
            "Writing cost-comparison-item-2025-final-version.md next.",
            "Writing cost-comparison-item-2025-final-version.md next",
        ),
        ("Next I will run the tests.", "Next I will run the tests"),
        ("Then install the update on staging.", "Then install the update on staging"),
        ("Checking whether the token is valid.", "Checking whether the token is valid"),
        ("Rotating the API key for staging.", "Rotating the API key for staging"),
        ("Reviewing the password reset flow.", "Reviewing the password reset flow"),
        ("Basic setup for the cost model.", "Basic setup for the cost model"),
        ("Checking the R&D budget.", "Checking the R&D budget"),
        ("Reading [the docs](https://example.com/docs) now.", "Reading the docs now"),
    ],
)
def test_sanitize_preserves_amounts_versions_file_names_and_prose(
    note: str, expected: str,
) -> None:
    assert sanitize_and_extract_direction(note, is_plan_step=False) == expected


@pytest.mark.parametrize(
    "step",
    [
        "Draft the cost section",
        "Testing 100,000 rows",
        "Write CSV export tests",
        "Check RM 22,000.00 ceiling against v1.2.3",
    ],
)
def test_sanitize_preserves_plain_plan_steps(step: str) -> None:
    assert sanitize_and_extract_direction(step, is_plan_step=True) == step


def test_sanitize_rejects_empty_oversized_incomplete_and_bounds_length() -> None:
    assert sanitize_and_extract_direction("", is_plan_step=False) is None
    assert sanitize_and_extract_direction("   \n\t ", is_plan_step=False) is None
    assert sanitize_and_extract_direction("Checking\x00secret", is_plan_step=False) is None
    assert (
        sanitize_and_extract_direction("Checking support. " * 300, is_plan_step=False)
        is None
    )
    assert (
        sanitize_and_extract_direction(
            "Checking support.\n```python\nprint(1)", is_plan_step=False
        )
        is None
    )
    assert (
        sanitize_and_extract_direction(
            "Checking support. `git status", is_plan_step=False
        )
        is None
    )
    assert (
        sanitize_and_extract_direction(
            "Checking <think>unclosed reasoning", is_plan_step=False
        )
        is None
    )
    long_step = "Verifying " + "cost-comparison-item " * 8
    bounded = sanitize_and_extract_direction(long_step, is_plan_step=True, max_chars=96)
    assert bounded is not None
    assert len(bounded) <= 96
    assert "…" in bounded


# --- RunDirectionTracker & SessionRunController -----------------------------------------


def test_tracker_precedence_sequence_origin_and_retirement() -> None:
    tracker = RunDirectionTracker()
    origin = _origin()

    assert tracker.register_run(
        _origin(store_identity=""),
    ) is False
    assert tracker.register_run(origin) is True

    # Note -> Plan -> Clear -> Unsafe note -> Late event.
    changed, snap = tracker.observe_note(origin, "Checking support.", sequence=1)
    assert changed is True and snap is not None
    assert snap.working_direction == "Checking support"
    assert snap.sequence == 1

    # Stale sequence rejected.
    changed_stale, _ = tracker.observe_note(origin, "Stale note.", sequence=1)
    assert changed_stale is False
    assert tracker.snapshot(origin.session_key).working_direction == "Checking support"  # type: ignore[union-attr]

    # Plan step takes precedence over pre-tool note.
    changed, snap = tracker.observe_plan(
        origin,
        [{"step": "Build status line v1.2.3", "status": "in_progress"}],
        sequence=2,
    )
    assert changed is True and snap is not None
    assert snap.working_direction == "Build status line v1.2.3"

    # Mismatched origin fields are rejected.
    for mismatch in (
        _origin(store_identity="store-2"),
        _origin(session_key="websocket:other"),
        _origin(incarnation="inc-2"),
        _origin(generation=1),
        _origin(turn_id="turn-2"),
        _origin(run_id="run-2"),
    ):
        ok, _ = tracker.observe_note(mismatch, "Hijacked direction.", sequence=10)
        assert ok is False
    assert tracker.snapshot(origin.session_key).working_direction == "Build status line v1.2.3"  # type: ignore[union-attr]

    # Plan clear falls back to latest safe note.
    changed, snap = tracker.clear_plan(origin, sequence=3)
    assert changed is True and snap is not None
    assert snap.working_direction == "Checking support"

    # Unsafe note clears direction to None.
    changed, snap = tracker.observe_note(
        origin, "Running `git status --short`", sequence=4
    )
    assert changed is True and snap is not None
    assert snap.working_direction is None

    # Retirement prevents late updates or re-registration of the same run_id.
    assert tracker.retire_run(origin.session_key, origin=origin) is True
    assert tracker.snapshot(origin.session_key) is None
    assert tracker.observe_note(origin, "Late note.", sequence=5) == (False, None)
    assert tracker.register_run(origin) is False


def test_run_controller_snapshot_publishes_while_running_and_retires_on_unregister() -> None:
    controller = SessionRunController()
    origin = _origin()
    handle = _handle(origin, steer_mailbox=None)
    controller.register(origin.session_key, handle)

    snap = controller.snapshot(origin.session_key)
    assert snap is not None
    assert snap["working_direction"] is None
    assert snap["direction_sequence"] == 0
    assert snap["can_steer"] is False

    updated = controller.observe_note(
        origin.session_key, origin, "Checking the RM 22,000.00 ceiling."
    )
    assert updated is not None
    assert updated["state"] == "running"
    assert updated["working_direction"] == "Checking the RM 22,000.00 ceiling"
    assert updated["direction_sequence"] == 1

    wire = encode_run_state("c1", RunStateEvent(run_state=updated))
    assert wire["run_state"] == updated

    assert controller.unregister(origin.session_key, handle) is True
    assert controller.snapshot(origin.session_key) is None
    assert controller.direction_tracker.snapshot(origin.session_key) is None


# --- AgentProgressHook streaming & non-streaming observation ----------------------------


@pytest.mark.parametrize("streaming", [False, True])
async def test_progress_hook_observes_pre_tool_notes_in_both_streaming_modes(
    streaming: bool,
) -> None:
    published: list[Any] = []
    observed: list[str] = []

    async def publish(event: Any) -> None:
        published.append(event)

    hook = AgentProgressHook(
        EventSink(publish),
        streaming=streaming,
        session_key="websocket:c1",
        on_public_note=observed.append,
    )
    ctx = AgentHookContext(
        iteration=0,
        messages=[],
        response=LLMResponse(
            content="<think>secret reasoning</think>Checking support.",
            tool_calls=[ToolCallRequest(id="call-1", name="exec", arguments={"command": "ls"})],
        ),
        tool_calls=[ToolCallRequest(id="call-1", name="exec", arguments={"command": "ls"})],
        streamed_content=streaming,
    )

    # Partial streams, reasoning, and tool outputs must NOT reach on_public_note.
    await hook.emit_reasoning("thinking...")
    await hook.on_stream(ctx, "Checking ")
    await hook.before_execute_tools(ctx)
    ctx.tool_events = [{"call_id": "call-1", "name": "exec", "status": "ok", "result": "raw output"}]
    await hook.after_iteration(ctx)

    assert observed == ["Checking support."]
    text_progress = [
        ev for ev in published
        if isinstance(ev, ProgressEvent) and not ev.tool_hint and not ev.reasoning_delta and not ev.reasoning_end and ev.content
    ]
    if streaming:
        assert text_progress == []
        assert any(isinstance(ev, StreamDeltaEvent) for ev in published)
    else:
        assert [ev.content for ev in text_progress] == ["Checking support."]


# --- End-to-end AgentLoop runtime wiring ------------------------------------------------


@pytest.mark.parametrize("streaming", [False, True])
async def test_agent_loop_tracks_note_plan_clear_unsafe_and_retires(
    monkeypatch, tmp_path, streaming: bool,
) -> None:
    provider = _ScriptedProvider([
        LLMResponse(
            content="<think>private</think>Checking the RM 22,000.00 ceiling.",
            tool_calls=[
                ToolCallRequest(
                    id="call-goal-1",
                    name="create_goal",
                    arguments={"objective": "Ship feature"},
                ),
                ToolCallRequest(
                    id="call-plan-1",
                    name="update_plan",
                    arguments={"plan": [{"step": "Reviewing proposal v1.2.3", "status": "in_progress"}]},
                ),
            ],
        ),
        LLMResponse(
            content="Checking support. https://example.com/status",
            tool_calls=[ToolCallRequest(
                id="call-plan-clear",
                name="update_plan",
                arguments={"plan": []},
            )],
        ),
        LLMResponse(
            content="Running `git status --short`",
            tool_calls=[ToolCallRequest(
                id="call-list-dir",
                name="list_dir",
                arguments={"path": "."},
            )],
        ),
        LLMResponse(
            content="",
            tool_calls=[ToolCallRequest(
                id="call-goal-complete",
                name="update_goal",
                arguments={"action": "complete", "recap": "Shipped."},
            )],
        ),
        LLMResponse(content="All done."),
    ])

    async with _running_composition(_config(tmp_path), provider, monkeypatch) as (handle, _run):
        agent = handle.agent
        key = "websocket:c1"
        run_state_frames: list[dict[str, Any] | None] = []
        original_publish_event = handle.bus.publish_event

        async def capture_publish_event(event: Any, **kwargs: Any) -> None:
            if isinstance(event, RunStateEvent):
                run_state_frames.append(dict(event.run_state) if event.run_state is not None else None)
            await original_publish_event(event, **kwargs)

        monkeypatch.setattr(handle.bus, "publish_event", capture_publish_event)

        streamed_chunks: list[str] = []

        async def on_stream(delta: str) -> None:
            streamed_chunks.append(delta)

        result = await agent.execute_turn(
            TurnRequest(
                content="/goal Ship feature",
                session_key=key,
                metadata={"webui_turn_id": "turn-e2e"},
                callbacks=TurnCallbacks(on_stream=on_stream if streaming else None),
            ),
        )
        assert result.content == "All done."
        # Handle had NO steer_mailbox (options.admission_scope was None), yet run_state was observed!
        assert any(frame is not None and frame.get("can_steer") is False for frame in run_state_frames)

        directions = [
            frame["working_direction"]
            for frame in run_state_frames
            if frame is not None and "working_direction" in frame
        ]
        # Initial None -> Note -> Plan -> Plan cleared (falls back to safe note) -> Unsafe note (None).
        assert "Checking the RM 22,000.00 ceiling" in directions
        assert "Reviewing proposal v1.2.3" in directions
        assert "Checking support" in directions
        assert directions[-1] is None
        assert not any("SENTINEL" in (d or "") for d in directions)
        assert not any("git status" in (d or "") for d in directions)

        # Sequences strictly monotonic across live frames.
        seqs = [
            frame["direction_sequence"]
            for frame in run_state_frames
            if frame is not None and "direction_sequence" in frame
        ]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)

        # Final frame retires the run and direction tracker entry.
        assert run_state_frames[-1] is None
        assert agent.run_state_for_key(key) is None
        assert agent.run_control.direction_tracker.snapshot(key) is None


async def test_agent_loop_rejects_mismatched_plan_event_and_suppresses_final_answer(
    monkeypatch, tmp_path,
) -> None:
    from kohaku.bus.runtime_events import PlanStateChanged, RuntimeEventContext

    provider = _ScriptedProvider([
        LLMResponse(
            content="Checking the RM 22,000.00 ceiling.",
            tool_calls=[ToolCallRequest(
                id="call-list",
                name="list_dir",
                arguments={"path": "."},
            )],
        ),
        LLMResponse(content="Final answer must never become working_direction."),
    ])
    async with _running_composition(_config(tmp_path), provider, monkeypatch) as (handle, _run):
        agent = handle.agent
        key = "websocket:reject-plan"
        run_state_frames: list[dict[str, Any] | None] = []
        original_publish_event = handle.bus.publish_event
        saw_note = asyncio.Event()

        async def capture_publish_event(event: Any, **kwargs: Any) -> None:
            if isinstance(event, RunStateEvent):
                frame = dict(event.run_state) if event.run_state is not None else None
                run_state_frames.append(frame)
                if frame and frame.get("working_direction") == "Checking the RM 22,000.00 ceiling":
                    saw_note.set()
            await original_publish_event(event, **kwargs)

        monkeypatch.setattr(handle.bus, "publish_event", capture_publish_event)

        # Hold the second LLM response long enough to inject a mismatched PlanStateChanged.
        second_gate = asyncio.Event()
        orig_chat = provider.chat

        async def gated_chat(*args: Any, **kwargs: Any) -> LLMResponse:
            if len(provider.requests) == 1:
                await second_gate.wait()
            return await orig_chat(*args, **kwargs)

        monkeypatch.setattr(provider, "chat", gated_chat)

        task = asyncio.create_task(
            agent.execute_turn(
                TurnRequest(
                    content="Check ceiling",
                    session_key=key,
                    metadata={"webui_turn_id": "turn-check"},
                ),
            )
        )
        await asyncio.wait_for(saw_note.wait(), timeout=5)
        active = agent.run_control.active_run(key)
        assert active is not None and active.origin is not None
        # Publish a PlanStateChanged with mismatched run_id and generation.
        await handle.bus.publish(
            PlanStateChanged(
                context=RuntimeEventContext(channel="websocket", chat_id="reject-plan", session_key=key),
                items=({"step": "Hijacked step", "status": "in_progress"},),
                store_identity=active.origin.store_identity,
                incarnation=active.origin.incarnation,
                generation=active.origin.generation + 1,
                turn_id=active.origin.turn_id,
                run_id="wrong-run",
            )
        )
        assert agent.run_state_for_key(key)["working_direction"] == "Checking the RM 22,000.00 ceiling"  # type: ignore[index]
        second_gate.set()
        await task

        directions = [
            frame["working_direction"]
            for frame in run_state_frames
            if frame is not None and "working_direction" in frame
        ]
        assert not any("Final answer" in (d or "") for d in directions)
        assert not any("Hijacked" in (d or "") for d in directions)


async def test_agent_loop_observes_standalone_plan_without_active_goal(
    monkeypatch, tmp_path,
) -> None:
    provider = _ScriptedProvider([
        LLMResponse(
            content="Found plan tool.",
            tool_calls=[ToolCallRequest(
                id="call-standalone-plan",
                name="update_plan",
                arguments={"plan": [{"step": "Standalone check RM 22,000.00", "status": "in_progress"}]},
            )],
        ),
        LLMResponse(
            content="Clearing standalone plan.",
            tool_calls=[ToolCallRequest(
                id="call-standalone-clear",
                name="update_plan",
                arguments={"plan": []},
            )],
        ),
        LLMResponse(content="Finished standalone."),
    ])
    cfg = _config(tmp_path)
    cfg.tools.plan.mode = "on"
    async with _running_composition(cfg, provider, monkeypatch) as (handle, _run):
        agent = handle.agent
        key = "websocket:standalone-plan"
        run_state_frames: list[dict[str, Any] | None] = []
        original_publish_event = handle.bus.publish_event

        async def capture_publish_event(event: Any, **kwargs: Any) -> None:
            if isinstance(event, RunStateEvent):
                run_state_frames.append(dict(event.run_state) if event.run_state is not None else None)
            await original_publish_event(event, **kwargs)

        monkeypatch.setattr(handle.bus, "publish_event", capture_publish_event)

        result = await agent.execute_turn(
            TurnRequest(
                content="Run standalone plan",
                session_key=key,
                metadata={"webui_turn_id": "turn-standalone"},
            ),
        )
        assert result.content == "Finished standalone."
        directions = [
            frame["working_direction"]
            for frame in run_state_frames
            if frame is not None and "working_direction" in frame
        ]
        assert "Standalone check RM 22,000.00" in directions
        assert directions[-1] == "Clearing standalone plan"
        assert run_state_frames[-1] is None


async def test_run_state_for_key_works_without_steer_mailbox_and_retires_on_reset(
    monkeypatch, tmp_path,
) -> None:
    provider = _ScriptedProvider([LLMResponse(content="done")], block_first=True)
    async with _running_composition(_config(tmp_path), provider, monkeypatch) as (handle, _run):
        agent = handle.agent
        key = "websocket:no-steer"
        task = asyncio.create_task(
            agent.execute_turn(
                TurnRequest(
                    content="hello",
                    session_key=key,
                    metadata={"webui_turn_id": "turn-no-steer"},
                ),
            )
        )
        try:
            await asyncio.wait_for(provider.first_started.wait(), timeout=5)
            active = agent.run_control.active_run(key)
            assert active is not None and active.steer_mailbox is None
            state = agent.run_state_for_key(key)
            assert state is not None
            assert state["can_steer"] is False
            assert state["working_direction"] is None
            assert state["direction_sequence"] == 0

            assert active.origin is not None
            updated = agent.run_control.observe_note(key, active.origin, "Checking proposal v1.2.3.")
            assert updated is not None
            assert agent.run_state_for_key(key)["working_direction"] == "Checking proposal v1.2.3"  # type: ignore[index]

            # Reset/discard retires the tracked direction immediately.
            agent.discard_session_file_state(key)
            assert agent.run_control.direction_tracker.snapshot(key) is None
        finally:
            provider.release_first.set()
            await task
        assert agent.run_state_for_key(key) is None
