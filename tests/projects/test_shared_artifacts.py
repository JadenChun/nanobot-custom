"""Tests for Increment-2 WP-8 owner-shared immutable read-only snapshots."""

from __future__ import annotations

import hashlib
import os
import stat
from datetime import timedelta
from pathlib import Path

import pytest

from kohaku.projects.models import SourceOrigin, WorkEntryPayload, utc_now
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
