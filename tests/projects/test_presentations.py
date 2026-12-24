"""Tests for Schema V3 delivered_presentations card binding and ordinal resolution."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from kohaku.projects.models import SourceOrigin
from kohaku.projects.presentations import PresentationItem, PresentationStore
from kohaku.projects.store import WorkStore


def _origin(
    *,
    store_identity: str = "store-1",
    session_key: str = "websocket:home",
    incarnation: str = "inc-1",
    generation: int = 0,
) -> SourceOrigin:
    return SourceOrigin(
        store_identity=store_identity,
        session_key=session_key,
        incarnation=incarnation,
        generation=generation,
    )


async def test_ordinal_resolution_remains_stable_after_reordering(tmp_path: Path) -> None:
    now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-1")
    await store.initialize()
    presentations = PresentationStore(store, now_fn=lambda: now)

    p1 = await store.create_project(name="Acme Proposal")
    p2 = await store.create_project(name="Beacon Audit")
    p3 = await store.create_project(name="Cedar Docs")

    origin = _origin()
    card = await presentations.record_presentation(
        origin=origin,
        message_id="msg-cards-1",
        audience="owner_home",
        card_kind="projects_summary",
        items=[
            PresentationItem(
                ordinal=1,
                item_type="project",
                item_id=p1.id,
                project_id=p1.id,
                revision=p1.revision,
                label="Acme Proposal",
            ),
            PresentationItem(
                ordinal=2,
                item_type="project",
                item_id=p2.id,
                project_id=p2.id,
                revision=p2.revision,
                label="Beacon Audit",
            ),
            PresentationItem(
                ordinal=3,
                item_type="project",
                item_id=p3.id,
                project_id=p3.id,
                revision=p3.revision,
                label="Cedar Docs",
            ),
        ],
    )

    # Simulate underlying WorkStore changes / reordering (p3 updated more recently than p2)
    await store.update_project(p3.id, expected_revision=p3.revision, purpose="Updated priority")

    # Resolving "the second one" strictly uses the original card binding -> Beacon Audit (p2)
    for phrase in ("the second one", "#2", "2nd", "second"):
        res = await presentations.resolve_reference(
            phrase,
            origin=origin,
            audience="owner_home",
            presentation_id=card.id,
        )
        assert res.status == "resolved"
        assert res.needs_clarification is False
        assert res.item is not None
        assert res.item.item_id == p2.id
        assert res.item.label == "Beacon Audit"

    # Also resolves against latest card when presentation_id is omitted
    latest_res = await presentations.resolve_reference(
        "the last one",
        origin=origin,
        audience="owner_home",
    )
    assert latest_res.status == "resolved"
    assert latest_res.item is not None
    assert latest_res.item.item_id == p3.id


async def test_origin_and_audience_isolation(tmp_path: Path) -> None:
    now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-1")
    await store.initialize()
    presentations = PresentationStore(store, now_fn=lambda: now)

    home_origin = _origin(session_key="websocket:home", generation=0)
    card = await presentations.record_presentation(
        origin=home_origin,
        message_id="msg-home-1",
        audience="owner_home",
        card_kind="attention_list",
        items=[
            PresentationItem(
                ordinal=1,
                item_type="assignment",
                item_id="ent_q1",
                project_id="proj_acme",
                revision=1,
                label="Approve RM 22,000 budget",
            )
        ],
    )

    # Reset generation (/new) cannot resolve old card
    reset_origin = _origin(session_key="websocket:home", generation=1)
    reset_res = await presentations.resolve_reference(
        "the first one",
        origin=reset_origin,
        audience="owner_home",
        presentation_id=card.id,
    )
    assert reset_res.status == "origin_mismatch"
    assert reset_res.needs_clarification is True
    assert reset_res.item is None

    # Different audience (worker session) cannot resolve owner_home card
    worker_res = await presentations.resolve_reference(
        "the first one",
        origin=home_origin,
        audience="worker:asgn_1",
        presentation_id=card.id,
    )
    assert worker_res.status == "origin_mismatch"
    assert worker_res.needs_clarification is True
    assert worker_res.item is None

    # Different session key cannot resolve without presentation_id either
    other_session = _origin(session_key="websocket:other")
    other_res = await presentations.resolve_reference(
        "the first one",
        origin=other_session,
        audience="owner_home",
    )
    assert other_res.status == "not_found"
    assert other_res.needs_clarification is True


async def test_expired_prose_ambiguous_and_out_of_range_clarifications(tmp_path: Path) -> None:
    clock = [datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)]
    store = WorkStore.for_runtime(tmp_path, owner_store_id="owner-1")
    await store.initialize()
    presentations = PresentationStore(store, now_fn=lambda: clock[0])
    origin = _origin()

    card = await presentations.record_presentation(
        origin=origin,
        message_id="msg-1",
        audience="owner_home",
        card_kind="attention_list",
        ttl_seconds=60.0,
        items=[
            PresentationItem(
                ordinal=1,
                item_type="assignment",
                item_id="ent_q1",
                project_id="proj_acme",
                revision=1,
                label="Acme Q4 budget approval",
            ),
            PresentationItem(
                ordinal=2,
                item_type="assignment",
                item_id="ent_q2",
                project_id="proj_acme2",
                revision=1,
                label="Acme Q3 budget approval",
            ),
        ],
    )

    # Free-form prose requires clarification
    prose_res = await presentations.resolve_reference(
        "the one we talked about earlier",
        origin=origin,
        audience="owner_home",
        presentation_id=card.id,
    )
    assert prose_res.status == "prose_clarify"
    assert prose_res.needs_clarification is True

    # Ambiguous partial substring matches both items -> ambiguous
    ambig_res = await presentations.resolve_reference(
        "Acme",
        origin=origin,
        audience="owner_home",
        presentation_id=card.id,
    )
    assert ambig_res.status == "ambiguous"
    assert ambig_res.needs_clarification is True
    assert len(ambig_res.candidates) == 2

    # Out-of-range ordinal -> invalid_reference
    oor_res = await presentations.resolve_reference(
        "the fifth one",
        origin=origin,
        audience="owner_home",
        presentation_id=card.id,
    )
    assert oor_res.status == "invalid_reference"
    assert oor_res.needs_clarification is True

    # Exact item_id resolves cleanly
    exact_res = await presentations.resolve_reference(
        "ent_q2",
        origin=origin,
        audience="owner_home",
        presentation_id=card.id,
    )
    assert exact_res.status == "resolved"
    assert exact_res.item is not None and exact_res.item.item_id == "ent_q2"

    # After TTL elapses -> expired
    clock[0] = clock[0] + timedelta(seconds=61)
    expired_res = await presentations.resolve_reference(
        "the second one",
        origin=origin,
        audience="owner_home",
    )
    assert expired_res.status == "expired"
    assert expired_res.needs_clarification is True
    assert expired_res.item is None
