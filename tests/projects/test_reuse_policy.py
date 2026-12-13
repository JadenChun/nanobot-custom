"""Tests for Increment-2 WP-8 session reuse and live-linking policy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kohaku.projects.models import SourceOrigin
from kohaku.projects.reuse_policy import ReuseDecision, ReusePolicy, evaluate_assignment_reuse
from kohaku.projects.store import WorkStore


def _origin(
    session_key: str = "webui:chat-1",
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


@dataclass(frozen=True)
class _FakeSourceState:
    store_identity: str
    session_key: str
    incarnation: str
    generation: int
    revision: int


@dataclass(frozen=True)
class _FakeSettledTurn:
    store_identity: str
    session_key: str
    incarnation: str
    generation: int
    turn_id: str | None
    run_id: str
    source_revision: int
    event_count: int
    settled_at: str
    disposition: str


@dataclass(frozen=True)
class _FakeSavedMeta:
    state: _FakeSourceState
    webui: bool = True
    workspace_scope: object = None
    workspace_scope_present: bool = False
    last_settled_turn: _FakeSettledTurn | None = None
    recovery_required: bool = False
    has_execution_lease: bool = False


class _FakeSavedSourceReader:
    def __init__(self, records: dict[str, _FakeSavedMeta]) -> None:
        self._records = records

    def read_saved_source_metadata(self, key: str) -> _FakeSavedMeta | None:
        return self._records.get(key)


class _FakeRunStateReader:
    def __init__(self, states: dict[str, dict[str, object]]) -> None:
        self._states = states

    def snapshot(self, session_key: str) -> dict[str, object] | None:
        return self._states.get(session_key)


class _FakeApprovalsReader:
    def __init__(self, pending: dict[str, list[object]]) -> None:
        self._pending = pending

    def pending_approvals_for_key(self, session_key: str) -> list[object]:
        return self._pending.get(session_key, [])


def _settled_meta(
    origin: SourceOrigin,
    *,
    revision: int = 4,
    workspace_scope: object = None,
    workspace_scope_present: bool = False,
    recovery_required: bool = False,
    has_execution_lease: bool = False,
    disposition: str = "completed",
    settled_origin: SourceOrigin | None = None,
) -> _FakeSavedMeta:
    settled_src = settled_origin or origin
    return _FakeSavedMeta(
        state=_FakeSourceState(
            store_identity=origin.store_identity,
            session_key=origin.session_key,
            incarnation=origin.incarnation,
            generation=origin.generation,
            revision=revision,
        ),
        workspace_scope=workspace_scope,
        workspace_scope_present=workspace_scope_present,
        last_settled_turn=_FakeSettledTurn(
            store_identity=settled_src.store_identity,
            session_key=settled_src.session_key,
            incarnation=settled_src.incarnation,
            generation=settled_src.generation,
            turn_id="turn-1",
            run_id="run-1",
            source_revision=revision,
            event_count=2,
            settled_at="2026-12-13T10:00:00+00:00",
            disposition=disposition,
        ),
        recovery_required=recovery_required,
        has_execution_lease=has_execution_lease,
    )


async def test_same_project_same_outcome_and_role_compatibility(tmp_path: Path) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-1")
    await store.initialize()

    folder = str(tmp_path / "repo")
    acme = await store.create_project(name="Acme", workspace_refs=[folder])
    out1 = await store.create_outcome(project_id=acme.id, objective="Cost proposal")
    origin = _origin("webui:acme-drafting")
    await store.link_session(
        origin=origin,
        project_id=acme.id,
        outcome_id=out1.id,
        role="drafting",
        started_source_revision=2,
    )
    meta = _settled_meta(
        origin,
        workspace_scope={"project_path": folder, "access_mode": "restricted"},
        workspace_scope_present=True,
    )

    allowed = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        outcome_id=out1.id,
        session_key=origin.session_key,
        role="drafting",
        source_reader=_FakeSavedSourceReader({origin.session_key: meta}),
    )
    assert isinstance(allowed, ReuseDecision)
    assert allowed.allowed is True
    assert allowed.requires_fresh_session is False
    assert allowed.reason_code == "same_outcome_compatible"

    wrong_role = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        outcome_id=out1.id,
        session_key=origin.session_key,
        role="research",
        saved_metadata=meta,
    )
    assert wrong_role.allowed is False
    assert wrong_role.requires_fresh_session is True
    assert wrong_role.reason_code == "incompatible_role"


async def test_same_project_new_outcome_requires_clean_boundary_and_compatible_history(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-1")
    await store.initialize()

    acme = await store.create_project(name="Acme")
    out1 = await store.create_outcome(project_id=acme.id, objective="Draft intro")
    out2 = await store.create_outcome(project_id=acme.id, objective="Draft costs")
    origin = _origin("webui:acme-worker")
    await store.link_session(
        origin=origin,
        project_id=acme.id,
        outcome_id=out1.id,
        role="drafting",
        started_source_revision=1,
    )
    meta = _settled_meta(origin, revision=4)

    # Retained history present without explicit compatibility verification -> recommend fresh session
    unverified = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        outcome_id=out2.id,
        session_key=origin.session_key,
        role="drafting",
        saved_metadata=meta,
        has_retained_history=True,
    )
    assert unverified.allowed is False
    assert unverified.requires_fresh_session is True
    assert unverified.reason_code == "new_outcome_context_incompatible"

    # Verified compatible history at clean turn boundary -> allowed
    compatible = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        outcome_id=out2.id,
        session_key=origin.session_key,
        role="drafting",
        saved_metadata=meta,
        has_retained_history=True,
        retained_history_compatible=True,
    )
    assert compatible.allowed is True
    assert compatible.requires_fresh_session is False
    assert compatible.reason_code == "same_project_new_outcome_compatible"

    # Pending uncommitted effects -> rejected even when history fits
    pending = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        outcome_id=out2.id,
        session_key=origin.session_key,
        role="drafting",
        saved_metadata=meta,
        has_retained_history=True,
        retained_history_compatible=True,
        pending_uncommitted_effects=True,
    )
    assert pending.allowed is False
    assert pending.reason_code == "pending_uncommitted_effects"


async def test_cross_project_relabeling_rejected_even_in_shared_folder_and_after_unlink(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-1")
    await store.initialize()

    shared_folder = str(tmp_path / "shared-repo")
    acme = await store.create_project(name="Acme", workspace_refs=[shared_folder])
    beacon = await store.create_project(name="Beacon", workspace_refs=[shared_folder])
    origin = _origin("webui:shared-chat")
    asg = await store.link_session(
        origin=origin,
        project_id=acme.id,
        role="research",
        started_source_revision=1,
    )
    meta = _settled_meta(
        origin,
        workspace_scope={"project_path": shared_folder, "access_mode": "restricted"},
        workspace_scope_present=True,
    )

    # Reject while active in Acme
    active_decision = await evaluate_assignment_reuse(
        store,
        project_id=beacon.id,
        session_key=origin.session_key,
        role="research",
        saved_metadata=meta,
    )
    assert active_decision.allowed is False
    assert active_decision.requires_fresh_session is True
    assert active_decision.reason_code == "cross_project_relabeling_rejected"

    # Retire Acme assignment (active = 0); historical assignment still blocks relabeling to Beacon
    await store.retire_assignment(
        asg.id, expected_revision=asg.revision, ended_source_revision=4
    )
    retired_decision = await evaluate_assignment_reuse(
        store,
        project_id=beacon.id,
        session_key=origin.session_key,
        role="research",
        saved_metadata=meta,
    )
    assert retired_decision.allowed is False
    assert retired_decision.requires_fresh_session is True
    assert retired_decision.reason_code == "cross_project_relabeling_rejected"


async def test_untracked_unknown_history_mixed_history_and_fresh_session(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-1")
    await store.initialize()

    acme = await store.create_project(name="Acme")
    origin = _origin("webui:manual-chat")
    meta = _settled_meta(origin, revision=5)

    # Untracked session with retained history -> reject with requires_fresh_session=True
    with_history = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        session_key=origin.session_key,
        role="research",
        saved_metadata=meta,
        has_retained_history=True,
    )
    assert with_history.allowed is False
    assert with_history.requires_fresh_session is True
    assert with_history.reason_code == "unknown_prior_history_rejected"

    # Untracked session with compacted summary -> reject with requires_fresh_session=True
    with_summary = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        session_key=origin.session_key,
        role="research",
        saved_metadata=meta,
        has_compacted_summary=True,
    )
    assert with_summary.allowed is False
    assert with_summary.requires_fresh_session is True
    assert with_summary.reason_code == "unknown_prior_history_rejected"

    # Fresh empty untracked session -> allowed
    fresh = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        session_key=origin.session_key,
        role="research",
        saved_metadata=_settled_meta(origin, revision=0),
        has_retained_history=False,
        has_compacted_summary=False,
    )
    assert fresh.allowed is True
    assert fresh.requires_fresh_session is False
    assert fresh.reason_code == "fresh_session_eligible"

    # Mixed history on same-project session -> rejected
    await store.link_session(origin=origin, project_id=acme.id, role="research")
    mixed = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        session_key=origin.session_key,
        role="research",
        saved_metadata=meta,
        has_mixed_history=True,
    )
    assert mixed.allowed is False
    assert mixed.requires_fresh_session is True
    assert mixed.reason_code == "mixed_history_rejected"


async def test_turn_boundary_authority_reset_and_workspace_scope_rejections(
    tmp_path: Path,
) -> None:
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-1")
    await store.initialize()

    acme_dir = str(tmp_path / "acme-dir")
    other_dir = str(tmp_path / "other-dir")
    acme = await store.create_project(name="Acme", workspace_refs=[acme_dir])
    origin = _origin("webui:worker-1", generation=0, incarnation="inc-1")
    await store.link_session(origin=origin, project_id=acme.id, role="coding")
    clean_meta = _settled_meta(origin, workspace_scope={"project_path": acme_dir})

    # Non-owner authority rejected
    non_owner = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        session_key=origin.session_key,
        role="coding",
        saved_metadata=clean_meta,
        actor_kind="worker",
    )
    assert non_owner.allowed is False
    assert non_owner.reason_code == "owner_authority_required"

    # Active running turn rejected
    running = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        session_key=origin.session_key,
        role="coding",
        saved_metadata=clean_meta,
        run_state_reader=_FakeRunStateReader({origin.session_key: {"state": "running"}}),
    )
    assert running.allowed is False
    assert running.reason_code == "active_turn_in_progress"

    # Unverified crash lease rejected
    crash = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        session_key=origin.session_key,
        role="coding",
        saved_metadata=_settled_meta(origin, recovery_required=True),
    )
    assert crash.allowed is False
    assert crash.reason_code == "unverified_crash_lease"

    # Active execution lease rejected
    lease = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        session_key=origin.session_key,
        role="coding",
        saved_metadata=_settled_meta(origin, has_execution_lease=True),
    )
    assert lease.allowed is False
    assert lease.reason_code == "active_execution_lease"

    # Pending approvals rejected
    approvals = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        session_key=origin.session_key,
        role="coding",
        saved_metadata=clean_meta,
        approvals_reader=_FakeApprovalsReader({origin.session_key: [object()]}),
    )
    assert approvals.allowed is False
    assert approvals.reason_code == "pending_approvals_present"

    # Workspace scope mismatch rejected
    bad_scope = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        session_key=origin.session_key,
        role="coding",
        saved_metadata=_settled_meta(
            origin,
            workspace_scope={"project_path": other_dir, "access_mode": "restricted"},
            workspace_scope_present=True,
        ),
    )
    assert bad_scope.allowed is False
    assert bad_scope.requires_fresh_session is True
    assert bad_scope.reason_code == "workspace_scope_mismatch"

    # Generation mismatch (/new reset): automatic reuse rejected, explicit reconnect allowed
    reset_origin = _origin("webui:worker-1", generation=1, incarnation="inc-1")
    reset_meta = _settled_meta(reset_origin, revision=0)
    auto_reset = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        session_key=origin.session_key,
        role="coding",
        saved_metadata=reset_meta,
        explicit_reconnect=False,
    )
    assert auto_reset.allowed is False
    assert auto_reset.reason_code == "session_reset_requires_reconnect"

    explicit_reset = await evaluate_assignment_reuse(
        store,
        project_id=acme.id,
        session_key=origin.session_key,
        role="coding",
        saved_metadata=reset_meta,
        explicit_reconnect=True,
    )
    assert explicit_reset.allowed is True
    assert explicit_reset.reason_code == "explicit_reconnect_eligible"

    # Incarnation mismatch (replaced): rejected and requires fresh replacement even if explicit_reconnect=True
    replaced_origin = _origin("webui:worker-1", generation=0, incarnation="inc-2")
    replaced = await ReusePolicy(store).evaluate(
        project_id=acme.id,
        session_key=origin.session_key,
        role="coding",
        saved_metadata=_settled_meta(replaced_origin, revision=0),
        explicit_reconnect=True,
    )
    assert replaced.allowed is False
    assert replaced.requires_fresh_session is True
    assert replaced.reason_code == "session_replaced_requires_replacement"
