"""The allocator owns a durable, single-use intent independent of callers."""

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest

from kohaku.security.workspace_access import build_workspace_scope
from kohaku.session.allocation import AllocationUnknownError, SandboxChat, SessionAllocator
from kohaku.session.manager import SessionManager
from kohaku.session.runtime_authority import DurableSessionAuthority


def allocator(root: Path) -> SessionAllocator:
    return SessionAllocator(SessionManager(root / "workspace", sessions_root=root / "sessions"))


def chat(root: Path) -> SandboxChat:
    return SandboxChat(
        "b" * 64, "d" * 64, "Research", "deep", "high", build_workspace_scope(root, "restricted"),
    )


async def test_independent_allocators(tmp_path: Path) -> None:
    spec = chat(tmp_path)

    def attempt() -> str | None:
        try:
            return allocator(tmp_path).allocate(spec).state.incarnation
        except AllocationUnknownError:
            return None  # Concurrent intent observed before source publication.

    results = await asyncio.gather(*(asyncio.to_thread(attempt) for _ in range(4)))
    reopened = allocator(tmp_path)
    source = reopened.lookup(spec.identity, spec.digest)
    assert set(results) - {None} == {source.state.incarnation}
    assert reopened.allocate(spec).state == source.state
    with pytest.raises(ValueError, match="payload changed"):
        reopened.allocate(replace(spec, title="Different"))
    with pytest.raises(ValueError, match="payload changed"):
        reopened.allocate(replace(spec, digest="a" * 64))
    assert len(list(reopened.sessions.sessions_dir.glob("*.jsonl"))) == 1


def test_untitled_chat_is_left_for_its_first_turn_to_name(tmp_path: Path) -> None:
    target = allocator(tmp_path)
    spec = replace(chat(tmp_path), title="")
    source = target.allocate(spec)
    assert target.allocate(spec).state == source.state
    saved = target.sessions.read_existing_canonical_source(spec.key)
    assert saved
    assert not {"title", "title_user_edited"} & saved[1].header["metadata"].keys()
    with pytest.raises(ValueError, match="Sandbox"):
        target.allocate(replace(spec, identity="c" * 64, title=" "))


@pytest.mark.parametrize("mode,selection", [("full", "user"), ("restricted", "tool")])
def test_reject_unverified_scope(tmp_path: Path, mode: str, selection: str) -> None:
    spec = replace(chat(tmp_path), scope=build_workspace_scope(
        tmp_path, mode, selection_source=selection,
    ))
    target = allocator(tmp_path)
    with pytest.raises(ValueError, match="Sandbox"):
        target.allocate(spec)
    assert not target.sessions.list_sessions()


async def test_managed_restart_reset_and_delete(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    spec = chat(tmp_path)
    lease = await DurableSessionAuthority(workspace, sessions_root=tmp_path / "sessions").acquire()
    try:
        state = SessionAllocator(lease.manager).allocate(spec).state
    finally:
        await lease.close()
    lease = await DurableSessionAuthority(workspace, sessions_root=tmp_path / "sessions").acquire()
    try:
        target = SessionAllocator(lease.manager)
        assert target.lookup(spec.identity, spec.digest).state == state
        lease.manager.reset_session(spec.key)
        with pytest.raises(AllocationUnknownError):
            target.allocate(spec)
        assert lease.manager.delete_session(spec.key)
        with pytest.raises(AllocationUnknownError):
            target.allocate(spec)
        assert lease.manager.resolve_session_mode(spec.key).state == "deleted"
    finally:
        await lease.close()


def test_spent_intent_is_not_reissued(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = allocator(tmp_path)
    spec = chat(tmp_path)

    def crash(chat: SandboxChat, incarnation: str) -> None:
        raise TimeoutError

    monkeypatch.setattr(target.sessions, "create_sandbox_chat", crash)
    with pytest.raises(TimeoutError):
        target.allocate(spec)
    with pytest.raises(AllocationUnknownError):
        allocator(tmp_path).allocate(spec)
    assert not target.sessions.list_sessions()
