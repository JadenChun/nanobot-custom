"""Scoped Stop with ordinary delegated work on two newly created chats."""

import asyncio
from pathlib import Path

from kohaku.agent.child_sessions import ChildAdmission, DelegationTree, DelegationTreePolicy
from kohaku.projects.lifecycle import LaunchRequest
from kohaku.projects.model_routing import resolve_routing_choice
from tests.projects.test_lifecycle import OWNER, service
from tests.providers.priority_provider_harness import PriorityProvider
from tests.providers.test_priority_provider import _RecordingLatencyProvider


async def test_stop_one_helper_while_another_waits_for_the_only_slot(tmp_path: Path) -> None:
    svc = service(tmp_path)
    sessions = svc.allocator.sessions
    sessions.workspace.mkdir(exist_ok=True)
    await svc.store.create_project(name="Proposal", project_id="p")
    tree = DelegationTree(sessions, policy=DelegationTreePolicy())
    inner = _RecordingLatencyProvider()
    inner.started_events["Draft"] = asyncio.Event()
    inner.release_gates["Draft"] = asyncio.Event()
    provider = PriorityProvider(inner, max_concurrent=1)

    async def helper(role: str):
        receipt = await svc.launch(
            OWNER,
            LaunchRequest(
                project_id="p",
                request_id=role,
                title=role,
                role=role,
                workspace=str(sessions.workspace.resolve()),
                choice=resolve_routing_choice(
                    svc.config(), preset_name="deep", scope="session_default"
                ),
            ),
        )
        assert receipt.origin
        key = receipt.origin.session_key
        child = await tree.reserve(
            parent=sessions.get_or_create(key),
            parent_key=key,
            assignment=role,
            attempt_id=role,
            policy_facts={"scope": role},
            runtime_generation=0,
        )
        assert isinstance(child, ChildAdmission)
        task = asyncio.create_task(provider.chat([{"role": "user", "content": role}]))
        await tree.attach_task(child.child_id, task)
        return key, task

    async with asyncio.timeout(10):
        draft, first = await helper("Draft")
        await inner.started_events["Draft"].wait()
        review, second = await helper("Review")
        await asyncio.sleep(0)
        assert tree.writer_roots() == {draft, review}
        assert inner.order == ["Draft"]
        await tree.stop_for_parent(draft)
        assert first.cancelled()
        assert tree.writer_roots() == {review}
        assert (await second).content == "reply:Review"
        assert inner.max_in_flight == 1
        assert sessions.read_existing_canonical_source(draft)
        await tree.stop_for_parent(review)
