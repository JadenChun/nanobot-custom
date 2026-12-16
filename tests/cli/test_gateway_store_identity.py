"""Real gateway composition adopts before source proofs and isolates memory in both modes."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from kohaku.agent.loop import AgentLoop
from kohaku.channels.manager import ChannelManager
from kohaku.config.schema import Config
from kohaku.projects.memory_guard import ProjectMemoryGuard
from kohaku.projects.models import SourceOrigin
from kohaku.projects.store import WorkStore
from kohaku.projects.store_identity import ORPHAN_STORES_NOTICE
from kohaku.runtime_composition import RuntimeComposition
from kohaku.session.runtime_authority import DurableSessionAuthority
from kohaku.session.store_identity import (
    adopt_sessions_store_identity,
    derived_sessions_store_identity,
    sessions_store_identity,
    store_identity_path,
)
from tests.cli.test_gateway_automation_boundary import _run_foreground_gateway
from tests.projects.dispatch_support import KEY, link


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("ambiguous", [False, True])
def test_gateway_adoption_order_notice_and_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool, ambiguous: bool,
) -> None:
    define = RuntimeComposition.define
    set_checker = AgentLoop.set_memory_eligibility_checker
    channel_init = ChannelManager.__init__
    observed: list[str] = []

    async def seed(config: Config) -> None:
        root = config.runtime_data_dir
        assert root is not None
        lease = await DurableSessionAuthority(
            config.workspace_path, sessions_root=root / "sessions",
        ).acquire()
        manager = lease.manager
        try:
            assert adopt_sessions_store_identity(
                manager.sessions_dir, "old-first", expected=None,
            ) == "old-first"
            manager.upsert_session_metadata(KEY, {"webui": True}, create_if_absent=True)
            origin = SourceOrigin.from_origin(manager._jsonl_store.source.load_source_snapshot(KEY).state)
            await link(WorkStore.for_runtime(root, owner_store_id="old-first"), origin)
            if ambiguous:
                await link(WorkStore.for_runtime(root, owner_store_id="old-second"), origin)
            # Simulate a pre-upgrade folder moved without a persisted identity.
            store_identity_path(manager.sessions_dir).unlink()
        finally:
            assert lease.close is not None
            await lease.close()

    def define_seeded(config, **kwargs):
        config.superagent.enabled = enabled
        asyncio.run(seed(config))
        return define(config, **kwargs)

    def check_memory(agent, checker):
        set_checker(agent, checker)
        assert isinstance(checker, ProjectMemoryGuard)
        assert not checker.is_session_memory_eligible(KEY)
        assert checker.is_session_memory_eligible("cli:ordinary")
        namespace = agent.sessions.sessions_dir
        expected = derived_sessions_store_identity(namespace) if ambiguous else "old-first"
        assert sessions_store_identity(namespace) == expected
        # This proof was built by DurableSessionAuthority before build_agent/build_channels.
        proof = agent.sessions._jsonl_store.saved_source_proof(KEY)
        assert proof is not None and proof.metadata.state.store_identity == expected
        observed.append("memory")

    def capture_channels(manager, *args, **kwargs):
        expected_notice = ORPHAN_STORES_NOTICE if ambiguous else (
            None if enabled else "Projects is turned off."
        )
        assert kwargs["webui_projects_unavailable_detail"] == expected_notice
        assert (kwargs["webui_projects_projection"] is None) == (ambiguous or not enabled)
        observed.append("notice")
        channel_init(manager, *args, **kwargs)

    monkeypatch.setattr(RuntimeComposition, "define", define_seeded)
    monkeypatch.setattr(AgentLoop, "set_memory_eligibility_checker", check_memory)
    monkeypatch.setattr(ChannelManager, "__init__", capture_channels)
    _run_foreground_gateway(
        tmp_path, monkeypatch, content="", dream=False, heartbeat=False, cursor=0,
    )
    assert observed == ["memory", "notice"]
