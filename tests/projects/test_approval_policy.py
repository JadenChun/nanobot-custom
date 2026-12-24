"""Home consent is checked on the destination queue, including after a settings change."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from kohaku.config.schema import Config, DispatchConfig
from kohaku.projects.approval_policy import HomeApprovalPolicy
from kohaku.projects.creation import ProjectCreation
from kohaku.projects.dispatcher import DispatchCapabilities, HomeConsent
from tests.projects.dispatch_support import KEY, request
from tests.projects.test_standalone_sessions import _chat


@pytest.mark.parametrize('change', ['full', 'off', 'dismiss'])
async def test_renew_queue_consent(tmp_path: Path, change: str) -> None:
    chat = await _chat(tmp_path)
    policy = SimpleNamespace(enabled=lambda: True, sandbox=lambda _: True)
    chat.dispatch.approval = cast(Any, policy)
    chat.dispatch.capabilities = DispatchCapabilities(True, True, True)
    message = "Don't include the tests. Keep the data intact."
    payload = dict(proposal_id='draft', mode='queue_next_turn', managed=True,
                   instruction=message, fit_rationale='Follow up',
                   workspace_scope={'shared_context_summary': ''})
    await chat.store.run_write(lambda c: c.execute(
        "INSERT INTO work_proposals VALUES('draft',NULL,?,?,'accepted',unixepoch()+900,NULL)",
        (chat.origin.model_dump_json(), json.dumps(payload)),
    ).rowcount)
    sent = await chat.dispatch.confirm_dispatch(
        operation_id='dispatch_draft', home_consent=HomeConsent(change != 'full', False),
        **{**request(chat.origin), 'project_id': None, 'instruction': message},
    )
    assert sent['status'] == 'queued'
    policy.enabled = lambda: change == 'full'
    policy.sandbox = lambda _: change != 'full'
    held = await chat.queue.release_next_eligible(
        KEY, settled_predecessor='turn_4', pre_release_gate=chat.dispatch.pre_release_gate,
    )
    assert held and held.status == 'held' and held.admitted_turn_id is None
    original, renewal = await chat.rows('work_proposals')
    data = json.loads(str(renewal['payload']))
    assert data['held_action'] == sent['action_id'] and data['full_access'] == (change == 'full')
    assert renewal['id'] != original['id'] and renewal['state'] == 'pending'
    work = []
    runtime = SimpleNamespace(
        dispatcher=chat.dispatch, spawn=work.append,
        agent=SimpleNamespace(sessions=chat.reader, run_control=SimpleNamespace(snapshot=lambda _: None)),
        invalidator=SimpleNamespace(notify_work_changed=lambda **_: None),
    )
    cards = ProjectCreation(cast(Any, runtime), home_key=lambda: KEY)
    await cards.decide(None, 'draft', 'accept')
    assert not work
    decision = 'dismiss' if change == 'dismiss' else 'accept'
    await asyncio.gather(*(cards.decide(None, str(renewal['id']), decision) for _ in range(2)))
    assert len(work) == int(decision == 'accept')
    await asyncio.gather(*work)
    old = chat.queue.lookup_receipt(KEY, sent['action_id'])
    assert old and old.status == 'withdrawn' and not old.admitted_turn_id
    attempts = await chat.rows('dispatch_attempts')
    assert len(attempts) == 1 + len(work)
    if work:
        new = chat.queue.lookup_receipt(KEY, str(attempts[-1]['action_id']))
        assert new and new.admitted_turn_id and new.instruction == message


def test_legacy_settings_never_enable_sends() -> None:
    assert not DispatchConfig.model_validate(dict(start=True, steer=True, next_turn=True,
                                                  autoApprove=True)).auto_approve_chats
    with pytest.raises(ValueError):
        DispatchConfig.model_validate({'autoApproveChats': 'true'})


@pytest.mark.parametrize('enabled', [False, True])
async def test_authority(tmp_path: Path, monkeypatch, enabled: bool) -> None:
    from kohaku.webui import sidebar_state

    monkeypatch.setattr(sidebar_state, 'webui_sidebar_state_path', lambda: tmp_path / 'state.json')
    chat = await _chat(tmp_path)
    config = Config()
    config.superagent.dispatch.auto_approve_chats = enabled
    header: dict[str, Any] = {}
    pending: dict[str, Any] = {}
    workspace = tmp_path / 'default'
    workspace.mkdir()
    other = tmp_path / 'other'
    other.mkdir()
    scope = {'project_path': str(other), 'selection_source': 'user', 'access_mode': 'restricted'}
    saved = SimpleNamespace(state=chat.origin, webui=True, workspace_scope_present=True,
                            workspace_scope=scope)
    desktop = SimpleNamespace(full_reference=lambda **_: None)
    sessions = SimpleNamespace(
        workspace=workspace, read_saved_source_metadata=lambda _: saved,
        read_session_metadata=lambda _: {'metadata': header}, desktop_permissions=desktop,
        read_next_turn_preferences=lambda _: pending, list_sessions=lambda: [{'key': KEY}],
    )
    resources = SimpleNamespace(folder_grants=None)
    agent = SimpleNamespace(sessions=sessions, context=resources)
    policy = HomeApprovalPolicy(cast(Any, agent), lambda: config)
    for action in ('read', 'status'):
        assert policy.can_automate(action)
    for action in ('stop', 'delete', 'archive', 'restore', 'link'):
        assert not policy.can_automate(action, origin=chat.origin)
    assert policy.can_automate('send', origin=chat.origin) == enabled
    assert policy.can_automate('start', folder=str(workspace)) == enabled
    for kwargs in ({'worktree': True}, {'replacement': True}):
        assert not policy.can_automate('start', folder=str(workspace), **kwargs)
    (workspace / 'escape').symlink_to(other, target_is_directory=True)
    assert not policy.can_automate('start', folder=str(workspace / 'escape'))
    header['workspace_scope'] = scope
    assert policy.can_automate('start', folder=str(other)) == enabled
    assert not policy.can_automate('start', folder=str(other), archived=frozenset([KEY]))
    scope['selection_source'] = 'tool'
    assert not policy.can_automate('start', folder=str(other))
    scope['selection_source'] = 'user'
    sidebar_state.set_chat_archived(KEY, True)
    assert not policy.can_automate('start', folder=str(other))
    resources.folder_grants = SimpleNamespace(is_private_path=lambda _: False,
        effective_grant_for=lambda _: SimpleNamespace(file_access='read_only'))
    assert not policy.can_automate('start', folder=str(workspace))
    scope['access_mode'] = 'full'
    assert not policy.sandbox(chat.origin)
    scope['access_mode'] = 'restricted'
    for prefs in ({'permission_mode': 'full'}, {'workspace_scope': {'access_mode': 'full'}}):
        pending.update(prefs)
        assert not policy.sandbox(chat.origin)
        pending.clear()
    desktop.full_reference = lambda **_: 'grant'
    assert not policy.sandbox(chat.origin)
    desktop.full_reference = lambda **_: None
    header['_nanobot_permission_mode'] = {
        'mode': 'full', 'source_binding': chat.origin.model_dump(exclude={'session_key'}),
    }
    assert not policy.sandbox(chat.origin)
    header['_nanobot_permission_mode'] = {}
    assert not policy.sandbox(chat.origin)


@pytest.mark.parametrize('steer', [False, True])
async def test_only_committed_home_input_is_projected(tmp_path: Path, steer: bool) -> None:
    from kohaku.bus.events import CommittedUserInput
    from kohaku.bus.outbound_events import UserInputEvent
    from kohaku.bus.queue import MessageBus
    from kohaku.bus.runtime_events import (
        InjectionCommitted,
        RuntimeEventContext,
        SessionTurnStarted,
        UserInputCommitted,
    )
    from kohaku.session.webui_turns import WebuiTurnCoordinator
    from kohaku.webui.metadata import WEBUI_DISPLAY_SOURCE_KEY

    chat = await _chat(tmp_path)
    state = chat.queue.backend.source.load_source_snapshot(KEY).state
    sessions = SimpleNamespace(
        get_or_create=lambda _: SimpleNamespace(metadata={}),
        read_saved_source_metadata=lambda _: SimpleNamespace(state=state, webui=True),
    )
    bus = MessageBus()
    coordinator = WebuiTurnCoordinator(bus, cast(Any, sessions), lambda _: None)
    ctx = RuntimeEventContext('websocket', 'draft', KEY, {
        'webui': True, '_home_dispatch': 'action', WEBUI_DISPLAY_SOURCE_KEY: state,
    })
    committed = CommittedUserInput('Review costs', (), (), 100, 'event_1')
    with coordinator.connected():
        await bus.publish(SessionTurnStarted(ctx))
        assert bus.outbound_size == 0
        await bus.publish(InjectionCommitted(ctx, input=committed) if steer else
                          UserInputCommitted(ctx, input=committed))
        assert bus.outbound_size == 1
        msg = await bus.consume_outbound()
        assert isinstance(msg.event, UserInputEvent)
        assert msg.event.input == committed and msg.metadata['_home_dispatch'] == 'action'
        assert msg.event.provenance == {'home_prompt_id': 'event_1'}


def test_live_switch_and_old_mobile_payload(tmp_path: Path) -> None:
    from kohaku.config.loader import load_config, save_config
    from kohaku.projects.model_routing import update_model_routing_settings

    path = tmp_path / 'config.json'
    cfg = Config()
    policy = HomeApprovalPolicy(cast(Any, SimpleNamespace(sessions=None)),
                                lambda: load_config(path, apply_network_policy=False))
    for key, value, expected in [('autoApproveSessionLaunch', True, False),
                                 ('autoApproveChats', True, True),
                                 ('auto_approve_session_launch', False, True),
                                 ('auto_approve_chats', False, False)]:
        update_model_routing_settings(cfg, {key: value})
        save_config(cfg, path)
        assert policy.enabled() is expected
