"""Tests for Increment-2 WP-8 owner-shared immutable read-only snapshots."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sqlite3
import stat
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, TypeVar

import pytest

import kohaku.projects.mutations as mutations
from kohaku.projects.models import SourceOrigin, WorkEntryPayload, utc_now
from kohaku.projects.mutations import ProjectsMutationService
from kohaku.projects.receipts import (
    OperationPayloadConflictError,
    OperationReceipt,
    get_receipt_by_operation_id,
)
from kohaku.projects.shared_artifacts import (
    SharedArtifactAccessError,
    SharedArtifactIntegrityError,
    SharedArtifactRecord,
    SharedArtifactStore,
    SnapshotRetentionPolicy,
)
from kohaku.projects.store import WorkStore


def _origin(
    session_key: str,
    *,
    store_identity: str = "store-alpha",
    incarnation: str = "inc-1",
    generation: int = 0,
) -> SourceOrigin:
    return SourceOrigin(
        store_identity=store_identity,
        session_key=session_key,
        incarnation=incarnation,
        generation=generation,
    )


async def test_explicit_share_folderless_handoff_and_readonly_permissions(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()

    # Folderless Acme project: Research hands off comparison v2 snapshot to Drafting
    acme = await store.create_project(name="Acme", workspace_refs=[])
    out = await store.create_outcome(project_id=acme.id, objective="Deliver proposal")
    research_origin = _origin("webui:acme-research")
    drafting_origin = _origin("webui:acme-drafting")
    await store.link_session(
        origin=research_origin, project_id=acme.id, outcome_id=out.id, role="research"
    )
    drafting_asg = await store.link_session(
        origin=drafting_origin, project_id=acme.id, outcome_id=out.id, role="drafting"
    )

    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    quote_file = evidence_dir / "comparison_v2.md"
    payload_bytes = b"# Vendor Comparison v2\nTotal support fee: RM 4,500.\n"
    quote_file.write_bytes(payload_bytes)

    pub_entry = await store.append_work_entry(
        project_id=acme.id,
        outcome_id=out.id,
        kind="result",
        actor_kind="worker",
        actor_id="webui:acme-research",
        payload=WorkEntryPayload(
            summary="Comparison v2 published",
            evidence_refs=[str(quote_file)],
            source_origin=research_origin,
        ),
    )

    artifacts = SharedArtifactStore(store)
    record = await artifacts.share_snapshot(
        project_id=acme.id,
        target_assignment_id=drafting_asg.id,
        source_origin=research_origin,
        target_origin=drafting_origin,
        source_path=quote_file,
        shared_by_actor_id="owner-1",
        source_entry_id=pub_entry.id,
        allowed_source_roots=[evidence_dir],
        label="comparison v2",
    )
    assert isinstance(record, SharedArtifactRecord)
    assert record.status == "active"
    assert record.byte_size == len(payload_bytes)
    assert record.sha256_digest == hashlib.sha256(payload_bytes).hexdigest()

    snap_path = Path(record.snapshot_path)
    assert snap_path.is_file()
    assert snap_path.parent == artifacts.snapshot_root.resolve()
    if os.name != "nt":
        assert stat.S_IMODE(snap_path.stat().st_mode) == stat.S_IRUSR

    # Editing the original source file afterwards does NOT mutate the immutable snapshot
    quote_file.write_bytes(b"MODIFIED LATER\n")

    content = await artifacts.read_snapshot(
        record.id,
        reader_origin=drafting_origin,
        reader_assignment_id=drafting_asg.id,
        expected_project_id=acme.id,
        expected_digest=record.sha256_digest,
    )
    assert content.data == payload_bytes
    assert "RM 4,500" in content.text
    assert content.sha256_digest == record.sha256_digest


async def test_altered_or_missing_snapshot_fails_digest_check(tmp_path: Path) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()

    acme = await store.create_project(name="Acme")
    src = _origin("webui:home")
    tgt = _origin("webui:drafting")
    tgt_asg = await store.link_session(origin=tgt, project_id=acme.id, role="drafting")

    source_file = tmp_path / "budget.txt"
    source_file.write_text("RM 25,000", encoding="utf-8")

    artifacts = SharedArtifactStore(store)
    record = await artifacts.share_snapshot(
        project_id=acme.id,
        target_assignment_id=tgt_asg.id,
        source_origin=src,
        target_origin=tgt,
        source_path=source_file,
        shared_by_actor_id="owner-1",
    )

    snap_path = Path(record.snapshot_path)
    if os.name != "nt":
        os.chmod(snap_path, stat.S_IRUSR | stat.S_IWUSR)
    snap_path.write_text("RM 99,999", encoding="utf-8")

    with pytest.raises(SharedArtifactIntegrityError):
        await artifacts.read_snapshot(
            record.id,
            reader_origin=tgt,
            reader_assignment_id=tgt_asg.id,
        )

    snap_path.unlink()
    with pytest.raises(SharedArtifactIntegrityError):
        await artifacts.read_snapshot(
            record.id,
            reader_origin=tgt,
            reader_assignment_id=tgt_asg.id,
        )


async def test_cross_assignment_cross_project_and_shared_folder_denied(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()

    shared_folder = tmp_path / "shared-repo"
    shared_folder.mkdir()
    acme = await store.create_project(name="Acme", workspace_refs=[str(shared_folder)])
    beacon = await store.create_project(name="Beacon", workspace_refs=[str(shared_folder)])

    src_origin = _origin("webui:acme-research")
    acme_drafting_origin = _origin("webui:acme-drafting")
    acme_reviewer_origin = _origin("webui:acme-reviewer")
    beacon_origin = _origin("webui:beacon-drafting")

    acme_drafting_asg = await store.link_session(
        origin=acme_drafting_origin, project_id=acme.id, role="drafting"
    )
    acme_reviewer_asg = await store.link_session(
        origin=acme_reviewer_origin, project_id=acme.id, role="reviewer"
    )
    beacon_asg = await store.link_session(
        origin=beacon_origin, project_id=beacon.id, role="drafting"
    )

    evidence = shared_folder / "acme_quote.txt"
    evidence.write_text("Acme confidential quote", encoding="utf-8")

    artifacts = SharedArtifactStore(store)
    record = await artifacts.share_snapshot(
        project_id=acme.id,
        target_assignment_id=acme_drafting_asg.id,
        source_origin=src_origin,
        target_origin=acme_drafting_origin,
        source_path=evidence,
        shared_by_actor_id="owner-1",
        allowed_source_roots=[shared_folder],
    )

    # Another assignment in the SAME project & SAME folder cannot read it even with ID + digest
    with pytest.raises(SharedArtifactAccessError):
        await artifacts.read_snapshot(
            record.id,
            reader_origin=acme_reviewer_origin,
            reader_assignment_id=acme_reviewer_asg.id,
            expected_digest=record.sha256_digest,
        )

    # Another project in the SAME folder cannot read it even passing target_assignment_id
    with pytest.raises(SharedArtifactAccessError):
        await artifacts.read_snapshot(
            record.id,
            reader_origin=beacon_origin,
            reader_assignment_id=acme_drafting_asg.id,
            expected_digest=record.sha256_digest,
        )
    with pytest.raises(SharedArtifactAccessError):
        await artifacts.read_snapshot(
            record.id,
            reader_origin=beacon_origin,
            reader_assignment_id=beacon_asg.id,
        )


async def test_security_controls_reject_symlinks_traversal_non_owner_and_unpublished(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()

    acme = await store.create_project(name="Acme")
    src = _origin("webui:home")
    tgt = _origin("webui:drafting")
    tgt_asg = await store.link_session(origin=tgt, project_id=acme.id, role="drafting")

    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    real_file = ws / "ok.txt"
    real_file.write_text("ok", encoding="utf-8")

    artifacts = SharedArtifactStore(store)

    # Non-owner rejected
    with pytest.raises(SharedArtifactAccessError):
        await artifacts.share_snapshot(
            project_id=acme.id,
            target_assignment_id=tgt_asg.id,
            source_origin=src,
            target_origin=tgt,
            source_path=real_file,
            shared_by_actor_id="worker-1",
            actor_kind="worker",
        )

    # Unpublished rejected
    with pytest.raises(SharedArtifactAccessError):
        await artifacts.share_snapshot(
            project_id=acme.id,
            target_assignment_id=tgt_asg.id,
            source_origin=src,
            target_origin=tgt,
            source_path=real_file,
            shared_by_actor_id="owner-1",
            published=False,
        )

    # Path traversal rejected
    with pytest.raises(SharedArtifactAccessError):
        await artifacts.share_snapshot(
            project_id=acme.id,
            target_assignment_id=tgt_asg.id,
            source_origin=src,
            target_origin=tgt,
            source_path="../outside.txt",
            source_workspace=ws,
            shared_by_actor_id="owner-1",
        )

    # Symlink rejected
    link_file = ws / "link.txt"
    try:
        link_file.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(SharedArtifactAccessError):
        await artifacts.share_snapshot(
            project_id=acme.id,
            target_assignment_id=tgt_asg.id,
            source_origin=src,
            target_origin=tgt,
            source_path=link_file,
            source_workspace=ws,
            allowed_source_roots=[ws],
            shared_by_actor_id="owner-1",
        )


async def test_revocation_on_unlink_reset_and_expired_cleanup(tmp_path: Path) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()

    acme = await store.create_project(name="Acme")
    src = _origin("webui:research")
    tgt1 = _origin("webui:draft-1", generation=0)
    tgt2 = _origin("webui:draft-2", generation=0)
    asg1 = await store.link_session(origin=tgt1, project_id=acme.id, role="drafting")
    asg2 = await store.link_session(origin=tgt2, project_id=acme.id, role="reviewer")

    f1 = tmp_path / "f1.txt"
    f1.write_text("file 1", encoding="utf-8")
    f2 = tmp_path / "f2.txt"
    f2.write_text("file 2", encoding="utf-8")

    artifacts = SharedArtifactStore(
        store,
        retention_policy=SnapshotRetentionPolicy(
            default_ttl_seconds=60.0,
            revoked_retention_seconds=30.0,
            expired_retention_seconds=10.0,
        ),
    )
    t0 = utc_now()
    rec1 = await artifacts.share_snapshot(
        project_id=acme.id,
        target_assignment_id=asg1.id,
        source_origin=src,
        target_origin=tgt1,
        source_path=f1,
        shared_by_actor_id="owner-1",
        expires_at=t0 + timedelta(seconds=60),
    )
    rec2 = await artifacts.share_snapshot(
        project_id=acme.id,
        target_assignment_id=asg2.id,
        source_origin=src,
        target_origin=tgt2,
        source_path=f2,
        shared_by_actor_id="owner-1",
        expires_at=t0 + timedelta(seconds=60),
    )

    # Unlink + revoke_for_assignment
    await store.retire_assignment(asg1.id, expected_revision=asg1.revision)
    with pytest.raises(SharedArtifactAccessError):
        await artifacts.read_snapshot(rec1.id, reader_origin=tgt1, now=t0 + timedelta(seconds=1))
    revoked_list = await artifacts.revoke_for_assignment(asg1.id, reason="unlink", now=t0)
    assert [r.id for r in revoked_list] == [rec1.id]
    assert revoked_list[0].status == "revoked"

    # /new reset on tgt2 -> generation=1 fails immediately, and revoke_for_origin revokes rec2
    tgt2_reset = _origin("webui:draft-2", generation=1)
    with pytest.raises(SharedArtifactAccessError):
        await artifacts.read_snapshot(rec2.id, reader_origin=tgt2_reset, now=t0 + timedelta(seconds=1))
    revoked_reset = await artifacts.revoke_for_origin(
        tgt2_reset, reason="session_reset", match_session_key=True, now=t0
    )
    assert [r.id for r in revoked_reset] == [rec2.id]

    # Within retention window -> files are NOT yet purged from disk
    cleaned_early = await artifacts.cleanup_expired_and_revoked(now=t0 + timedelta(seconds=10))
    assert cleaned_early == 0
    assert Path(rec1.snapshot_path).exists()
    assert Path(rec2.snapshot_path).exists()

    # Past retention window -> files are deleted from disk
    cleaned_after = await artifacts.cleanup_expired_and_revoked(now=t0 + timedelta(seconds=45))
    assert cleaned_after == 2
    assert not Path(rec1.snapshot_path).exists()
    assert not Path(rec2.snapshot_path).exists()

    # Test TTL expiration & cleanup
    asg3_origin = _origin("webui:draft-3")
    asg3 = await store.link_session(origin=asg3_origin, project_id=acme.id, role="coding")
    rec3 = await artifacts.share_snapshot(
        project_id=acme.id,
        target_assignment_id=asg3.id,
        source_origin=src,
        target_origin=asg3_origin,
        source_path=f1,
        shared_by_actor_id="owner-1",
        ttl_seconds=5.0,
    )
    assert rec3.expires_at is not None
    future_past_ttl = rec3.expires_at + timedelta(seconds=1)
    with pytest.raises(SharedArtifactAccessError):
        await artifacts.read_snapshot(rec3.id, reader_origin=asg3_origin, now=future_past_ttl)
    cleaned_exp = await artifacts.cleanup_expired_and_revoked(
        now=future_past_ttl + timedelta(seconds=15)
    )
    assert cleaned_exp == 1
    assert not Path(rec3.snapshot_path).exists()
    got3 = await artifacts.get_artifact(rec3.id)
    assert got3 is not None and got3.status == "expired"


@dataclass(frozen=True)
class _ShareSetup:
    store: WorkStore
    artifacts: SharedArtifactStore
    service: ProjectsMutationService
    project_id: str
    assignment_id: str
    source: SourceOrigin
    target: SourceOrigin
    source_file: Path

    async def share(self, *, operation_id: str = "op-share", label: str = "") -> dict[str, Any]:
        return await self.service.share_artifact(
            operation_id=operation_id,
            project_id=self.project_id,
            target_assignment_id=self.assignment_id,
            source_session_key=self.source.session_key,
            source_path=str(self.source_file),
            label=label or None,
        )


async def _setup_share(tmp_path: Path) -> _ShareSetup:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    await store.initialize()
    project = await store.create_project(name="Artifact atomicity")
    source = _origin("webui:source")
    target = _origin("webui:target")
    await store.link_session(origin=source, project_id=project.id, role="research")
    assignment = await store.link_session(origin=target, project_id=project.id, role="drafting")
    source_file = tmp_path / "source.txt"
    source_file.write_text("Immutable content", encoding="utf-8")
    artifacts = SharedArtifactStore(store)
    return _ShareSetup(
        store=store,
        artifacts=artifacts,
        service=ProjectsMutationService(store, shared_artifacts=artifacts),
        project_id=project.id,
        assignment_id=assignment.id,
        source=source,
        target=target,
        source_file=source_file,
    )


async def _artifact_count(store: WorkStore) -> int:
    return await store.run_read(
        lambda conn: int(conn.execute("SELECT COUNT(*) FROM shared_artifacts").fetchone()[0])
    )


@pytest.mark.parametrize("fail_receipt", [False, True])
async def test_share_row_and_receipt_commit_or_rollback_together(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_receipt: bool
) -> None:
    setup = await _setup_share(tmp_path)
    original_record = mutations.record_receipt_in_tx

    def record_then_fail(*args: Any, **kwargs: Any) -> OperationReceipt:
        receipt = original_record(*args, **kwargs)
        if fail_receipt:
            raise RuntimeError("receipt hook failed after insert")
        return receipt

    monkeypatch.setattr(mutations, "record_receipt_in_tx", record_then_fail)
    if fail_receipt:
        with pytest.raises(RuntimeError, match="receipt hook failed"):
            await setup.share()
        assert await _artifact_count(setup.store) == 0
        assert await get_receipt_by_operation_id(setup.store, "op-share") is None
        assert list(setup.artifacts.snapshot_root.iterdir()) == []
    else:
        response = await setup.share()
        receipt = await get_receipt_by_operation_id(setup.store, "op-share")
        assert receipt is not None and receipt.result == response
        assert await _artifact_count(setup.store) == 1
        record = await setup.artifacts.get_artifact(response["artifact"]["id"])
        assert record is not None and record.status == "active"
        assert Path(record.snapshot_path).is_file()


async def test_share_replay_uses_original_artifact_and_rejects_payload_conflict(
    tmp_path: Path,
) -> None:
    setup = await _setup_share(tmp_path)
    first = await setup.share()
    # The existing preflight replay works even if the source has gone away.
    setup.source_file.unlink()
    replay = await setup.share()
    assert replay == {**first, "replayed": True}
    assert await _artifact_count(setup.store) == 1
    assert len(list(setup.artifacts.snapshot_root.iterdir())) == 1
    with pytest.raises(OperationPayloadConflictError):
        await setup.share(label="Different payload")


@pytest.mark.parametrize("conflicting_payload", [False, True])
async def test_concurrent_share_rechecks_receipt_and_discards_redundant_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, conflicting_payload: bool
) -> None:
    setup = await _setup_share(tmp_path)
    prepared = threading.Barrier(2)
    original_write = setup.artifacts._write_readonly_snapshot_sync  # pyright: ignore[reportPrivateUsage]

    def prepare_both(artifact_id: str, data: bytes) -> tuple[Path, str]:
        result = original_write(artifact_id, data)
        prepared.wait(timeout=10)
        return result

    monkeypatch.setattr(setup.artifacts, "_write_readonly_snapshot_sync", prepare_both)
    results = await asyncio.gather(
        setup.share(),
        setup.share(label="Different payload" if conflicting_payload else ""),
        return_exceptions=True,
    )
    bodies = [result for result in results if isinstance(result, dict)]
    if conflicting_payload:
        assert len(bodies) == 1
        assert sum(isinstance(result, OperationPayloadConflictError) for result in results) == 1
    else:
        assert len(bodies) == 2
        assert sorted(body["replayed"] for body in bodies) == [False, True]
        assert bodies[0]["artifact"] == bodies[1]["artifact"]
    assert await _artifact_count(setup.store) == 1
    receipt = await get_receipt_by_operation_id(setup.store, "op-share")
    assert receipt is not None and receipt.result["artifact"] == bodies[0]["artifact"]
    assert len(list(setup.artifacts.snapshot_root.iterdir())) == 1


_WriteResult = TypeVar("_WriteResult")


@pytest.mark.parametrize("fail_worker", [False, True])
async def test_cancelled_share_waits_for_persist_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_worker: bool
) -> None:
    setup = await _setup_share(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    original_write = setup.store.run_write_sync

    def blocked_write(fn: Callable[[sqlite3.Connection], _WriteResult]) -> _WriteResult:
        def blocked(conn: sqlite3.Connection) -> _WriteResult:
            result = fn(conn)
            entered.set()
            assert release.wait(timeout=10), "persist worker was not released"
            if fail_worker:
                raise RuntimeError("persist worker failed")
            return result

        return original_write(blocked)

    monkeypatch.setattr(setup.store, "run_write_sync", blocked_write)
    task = asyncio.create_task(setup.share())
    try:
        assert await asyncio.to_thread(entered.wait, 10), "persist worker did not start"
        files = list(setup.artifacts.snapshot_root.iterdir())
        assert len(files) == 1
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        task.cancel()  # Repeated Stop/cancel requests must not abandon the worker either.
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=10)
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    receipt = await get_receipt_by_operation_id(setup.store, "op-share")
    if fail_worker:
        assert receipt is None
        assert await _artifact_count(setup.store) == 0
        assert not files[0].exists()
    else:
        assert receipt is not None
        record = await setup.artifacts.get_artifact(receipt.result["artifact"]["id"])
        assert record is not None and record.status == "active"
        assert files[0].is_file()
        content = await setup.artifacts.read_snapshot(record.id, reader_origin=setup.target)
        assert content.text == "Immutable content"


async def test_cancelled_share_waits_for_file_preparation_and_removes_orphan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = await _setup_share(tmp_path)
    prepared = threading.Event()
    release = threading.Event()
    original_write = setup.artifacts._write_readonly_snapshot_sync  # pyright: ignore[reportPrivateUsage]

    def blocked_prepare(artifact_id: str, data: bytes) -> tuple[Path, str]:
        result = original_write(artifact_id, data)
        prepared.set()
        assert release.wait(timeout=10), "preparation worker was not released"
        return result

    monkeypatch.setattr(setup.artifacts, "_write_readonly_snapshot_sync", blocked_prepare)
    task = asyncio.create_task(setup.share())
    try:
        assert await asyncio.to_thread(prepared.wait, 10), "preparation worker did not start"
        assert len(list(setup.artifacts.snapshot_root.iterdir())) == 1
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=10)
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert await _artifact_count(setup.store) == 0
    assert await get_receipt_by_operation_id(setup.store, "op-share") is None
    assert list(setup.artifacts.snapshot_root.iterdir()) == []


async def test_artifact_sweep_removes_only_old_regular_orphans_and_revokes_missing(
    tmp_path: Path,
) -> None:
    setup = await _setup_share(tmp_path)
    missing = (await setup.share())["artifact"]
    retained = (await setup.share(operation_id="op-retained"))["artifact"]
    missing_record = await setup.artifacts.get_artifact(missing["id"])
    retained_record = await setup.artifacts.get_artifact(retained["id"])
    assert missing_record is not None and retained_record is not None
    Path(missing_record.snapshot_path).unlink()
    root = setup.artifacts.snapshot_root
    orphan = root / f"art_{'a' * 32}.blob"
    orphan_tmp = root / f".art_{'b' * 32}.{'c' * 32}.tmp"
    recent = root / f"art_{'d' * 32}.blob"
    unrelated = root / "unrelated.txt"
    directory = root / f"art_{'e' * 32}.blob"
    directory.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"do not touch")
    symlink = root / f"art_{'f' * 32}.blob"
    symlink.symlink_to(outside)
    dangling = root / f"art_{'0' * 32}.blob"
    dangling.symlink_to(tmp_path / "absent.txt")
    now = utc_now()
    old = (now - timedelta(minutes=11)).timestamp()
    for file in (orphan, orphan_tmp, recent, unrelated):
        file.write_bytes(b"snapshot")
    for file in (orphan, orphan_tmp, unrelated, directory, Path(retained_record.snapshot_path)):
        os.utime(file, (old, old))
    assert await setup.artifacts.cleanup_expired_and_revoked(now=now) == 2
    assert not orphan.exists() and not orphan_tmp.exists()
    assert recent.is_file() and unrelated.is_file() and directory.is_dir()
    assert symlink.is_symlink() and dangling.is_symlink()
    assert outside.read_bytes() == b"do not touch"
    assert Path(retained_record.snapshot_path).is_file()
    repaired = await setup.artifacts.get_artifact(missing_record.id)
    assert repaired is not None and repaired.status == "revoked"
    assert repaired.revoked_reason == "snapshot_missing"
    with pytest.raises(SharedArtifactAccessError, match="revoked"):
        await setup.artifacts.read_snapshot(missing_record.id, reader_origin=setup.target)
    assert await setup.artifacts.cleanup_expired_and_revoked(now=now) == 0


async def test_artifact_sweep_preserves_share_prepared_before_row_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = await _setup_share(tmp_path)
    prepared = threading.Event()
    release = threading.Event()
    original_write = setup.artifacts._write_readonly_snapshot_sync  # pyright: ignore[reportPrivateUsage]

    def blocked_prepare(artifact_id: str, data: bytes) -> tuple[Path, str]:
        result = original_write(artifact_id, data)
        prepared.set()
        assert release.wait(timeout=10), "preparation worker was not released"
        return result

    monkeypatch.setattr(setup.artifacts, "_write_readonly_snapshot_sync", blocked_prepare)
    task = asyncio.create_task(setup.share())
    try:
        assert await asyncio.to_thread(prepared.wait, 10), "preparation worker did not start"
        assert await setup.artifacts.cleanup_expired_and_revoked() == 0
        assert len(list(setup.artifacts.snapshot_root.iterdir())) == 1
        release.set()
        response = await asyncio.wait_for(task, timeout=10)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    record = await setup.artifacts.get_artifact(response["artifact"]["id"])
    assert record is not None and record.status == "active"
    assert Path(record.snapshot_path).is_file()


def test_share_requires_same_work_store_runner(tmp_path: Path) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-main")
    other = WorkStore.for_runtime(tmp_path / "other", owner_store_id="owner-main")
    with pytest.raises(ValueError, match="same WorkStore runner"):
        ProjectsMutationService(store, shared_artifacts=SharedArtifactStore(other))
