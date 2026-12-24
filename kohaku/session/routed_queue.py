"""Destination receipts. No client, helper queue or dispatch database is required.

Session files lock serializes capacity and receipt CAS across processes. Never
await under that lock. A refused or interrupted gate never woke the turn, so it
leaves a held reservation. Held and queued rows are owner-withdrawable; an
ambiguous unconfirmed row ends only by explicit owner acknowledgement. Nothing
here is ever replayed automatically.
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from kohaku.session.execution_owner import ExecutionBusyError, execution_lock_guard
from kohaku.session.input_attempt import InputAttemptSource as SourceOrigin
from kohaku.session.input_attempt import RoutedActionEvidence
from kohaku.session.manager import JsonlSessionStore, SessionStorageError
from kohaku.session.source_store import SourceSnapshot, verified_settled_turn_summary

RoutedInputMode = Literal["start", "steer", "next_turn"]
RoutedInputStatus = Literal[
    "queued", "authorized", "consumed", "held", "rejected", "unconfirmed", "withdrawn"
]


@dataclass(frozen=True)
class PreReleaseDecision:
    allowed: bool
    status: Literal["authorized", "held", "rejected", "unconfirmed"]
    reason: str | None = None
    review_flagged: bool = False


class OneActionModelBinding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    preset: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    locality: str = Field(min_length=1)
    reasoning_effort: str | None = None
    config_fingerprint: str = Field(min_length=1)


class RoutedInputRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    action_id: str = Field(min_length=1)
    owner_id: str = Field(min_length=1)
    session_key: str
    source_origin: SourceOrigin
    mode: RoutedInputMode
    instruction: str = Field(min_length=1, repr=False)
    payload_digest: str = Field(min_length=1)
    predecessor_turn_id: str | None = None
    target_run_id: str | None = None
    target_turn_id: str | None = None
    one_action_model_binding: OneActionModelBinding | None = None
    order_index: int = 0
    status: RoutedInputStatus = "queued"
    receipt_id: str = Field(default_factory=lambda: uuid4().hex)
    followup_id: str | None = None
    admitted_turn_id: str | None = None
    hold_reason: str | None = None
    authorized_event_count: int | None = None
    review_flagged: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def evidence(self) -> RoutedActionEvidence:
        return RoutedActionEvidence(
            self.action_id, self.payload_digest, self.mode, self.source_origin
        )


PreReleaseGate = Callable[[RoutedInputRecord], Awaitable[PreReleaseDecision]]
Delivery = Callable[[RoutedInputRecord], Awaitable[bool]]
_records = TypeAdapter(list[RoutedInputRecord])
# Held rows stay counted until the owner withdraws them; they are never released.
_pending = {"queued", "authorized", "unconfirmed", "held"}
_terminal = {"consumed", "withdrawn", "rejected"}
# Destination hold_reason for an owner-acknowledged "not delivered, do not resend".
MARKED_NOT_SENT = "marked_not_sent"


class CapacityExceededError(RuntimeError):
    """Pending routed work has reached a destination limit."""


def _sync(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class DestinationRoutedQueue:
    """One ledger per store makes owner-wide capacity a single atomic update."""

    def __init__(
        self,
        backend: JsonlSessionStore,
        *,
        max_pending_per_owner: int = 32,
        max_pending_per_session: int = 4,
        active_steer: Callable[[str], tuple[str, str] | None] | None = None,
        deliver_steer: Delivery | None = None,
        wake_turn: Callable[[RoutedInputRecord], None] | None = None,
        direct_pending: Callable[[RoutedInputRecord], bool] | None = None,
    ) -> None:
        self.direct_pending = direct_pending
        self.wake_turn = wake_turn
        self.backend = backend
        # Managed source inventories reject new top-level names. Keep this private
        # ledger beside the execution locks, outside the per-session lock filenames.
        self.path = backend.sessions_dir / ".execution-locks" / ".routed-queue.json"
        self.owner_limit = max_pending_per_owner
        self.session_limit = max_pending_per_session
        # A live adapter returns (run, turn) only while capable of steering.
        self.active_steer = active_steer
        self.deliver_steer = deliver_steer

    def _read(self) -> list[RoutedInputRecord]:
        if self.path.parent.is_symlink() or self.path.is_symlink():
            raise ValueError("Unsafe routed queue path")
        try:
            with os.fdopen(os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
                return _records.validate_json(stream.read())
        except FileNotFoundError:
            return []

    def _save(self, rows: list[RoutedInputRecord]) -> None:
        directory = self.path.parent
        if directory.is_symlink() or self.path.is_symlink():
            raise ValueError("Unsafe routed queue path")
        if not directory.exists():
            directory.mkdir(mode=0o700, exist_ok=True)
            _sync(directory.parent)
        tmp = directory / (uuid4().hex + ".tmp")
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(_records.dump_json(rows))
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, self.path)
            _sync(directory)
        finally:
            tmp.unlink(missing_ok=True)

    def snapshot_records(self) -> list[RoutedInputRecord]:
        """One coherent delivery snapshot, with no admission or wake side effects."""
        with self.backend.locked_session_files():
            return self._read()

    def interrupt_verified(
        self, verify: Callable[[list[RoutedInputRecord]], set[str]],
    ) -> list[RoutedInputRecord]:
        """One startup snapshot/save. The owner selects verified receipt bindings.

        The callback is synchronous and receives immutable records. It must not
        await or open a SQLite write transaction. Suspect evidence is preserved.
        """
        with self.backend.locked_session_files():
            rows = self._read()
            verified = verify(rows)
            result: list[RoutedInputRecord] = []
            for row in rows:
                status, reason = row.status, row.hold_reason
                if row.receipt_id in verified:
                    if status == "authorized":
                        status, reason = "unconfirmed", "delivery_interrupted"
                    elif status == "queued" or (status == "unconfirmed" and reason == "gate_pending"):
                        status, reason = "held", "gate_interrupted"
                if (status, reason) != (row.status, row.hold_reason):
                    row = row.model_copy(update={
                        "status": status, "hold_reason": reason, "updated_at": datetime.now(UTC),
                    })
                result.append(row)
            if result != rows:
                self._save(result)
            return result

    def reconcile_session(self, session_key: str) -> list[RoutedInputRecord]:
        with self.backend.locked_session_files():
            return [r for r in self._read() if r.session_key == session_key]

    def lookup_receipt(self, session_key: str, action_id: str) -> RoutedInputRecord | None:
        return next(
            (r for r in self.reconcile_session(session_key) if r.action_id == action_id), None
        )

    def _transition(
        self,
        old: RoutedInputRecord,
        status: RoutedInputStatus,
        reason: str | None = None,
        expected_gate: RoutedInputRecord | None = None,
        **updates: object,
    ) -> RoutedInputRecord:
        with self.backend.locked_session_files():
            rows = self._read()
            # Callers may hold a stale copy; always update the durable row in place.
            i = next((n for n, r in enumerate(rows) if r.receipt_id == old.receipt_id), None)
            if i is None:
                raise ValueError("Unknown routed receipt")
            current = rows[i]
            # A synchronous mailbox consumer or an owner withdrawal can win while
            # delivery or the gate is awaiting; terminal destination truth stands.
            if current.status in _terminal:
                return current
            if expected_gate is not None and (
                current != expected_gate
                or current.status != "unconfirmed"
                or current.hold_reason != "gate_pending"
            ):
                return current
            rows[i] = current.model_copy(
                update=dict(
                    status=status, hold_reason=reason, updated_at=datetime.now(UTC), **updates
                )
            )
            self._save(rows)
            return rows[i]

    def withdraw_action(
        self, session_key: str, action_id: str, *, acknowledge_uncertain: bool = False
    ) -> RoutedInputRecord | None:
        """Withdraw rows that provably never woke a turn.

        ``queued`` and ``held`` rows were never admitted. An ``unconfirmed`` row is
        ambiguous; only an explicit owner acknowledgement closes it as "not
        delivered, do not resend". It is never replayed. Anything else returns the
        current receipt for reconciliation.
        """
        with self.backend.locked_session_files():
            row = self.lookup_receipt(session_key, action_id)
            if row and row.status in ("queued", "held"):
                return self._transition(row, "withdrawn")
            if row and row.status == "unconfirmed" and acknowledge_uncertain:
                return self._transition(row, "withdrawn", MARKED_NOT_SENT)
            return row

    def hold_interrupted_gates(self) -> list[RoutedInputRecord]:
        """Startup only: a gate that never returned never woke its turn or steer."""
        with self.backend.locked_session_files():
            rows = self._read()
            changed: list[RoutedInputRecord] = []
            now = datetime.now(UTC)
            for i, row in enumerate(rows):
                if row.status == "unconfirmed" and row.hold_reason == "gate_pending":
                    rows[i] = row.model_copy(
                        update={
                            "status": "held",
                            "hold_reason": "gate_interrupted",
                            "updated_at": now,
                        }
                    )
                    changed.append(rows[i])
            if changed:
                self._save(rows)
            return changed

    def confirm_consumed(
        self, session_key: str, action_id: str, *, delivery_id: str
    ) -> RoutedInputRecord:
        """Called only with positive canonical turn or mailbox consumption evidence."""
        with self.backend.locked_session_files():
            row = self.lookup_receipt(session_key, action_id)
            if (
                not row
                or row.hold_reason == "gate_pending"
                or not delivery_id
                or delivery_id != (row.followup_id or row.admitted_turn_id)
            ):
                raise ValueError("Mismatched delivery evidence")
            if row.status == "consumed":
                return row
            if row.status not in ("authorized", "unconfirmed"):
                raise ValueError("No delivery outstanding")
            return self._transition(row, "consumed")

    def _snapshot(self, row: RoutedInputRecord) -> SourceSnapshot | None:
        try:
            snapshot = self.backend.source.load_source_snapshot(row.session_key)
        except (FileNotFoundError, SessionStorageError):
            return None
        return snapshot if SourceOrigin.from_state(snapshot.state) == row.source_origin else None

    def _reserve(self, row: RoutedInputRecord) -> tuple[RoutedInputRecord, bool]:
        with self.backend.locked_session_files():
            rows = self._read()
            for prior in rows:
                if prior.action_id == row.action_id:
                    if (
                        prior.evidence() != row.evidence()
                        or prior.owner_id != row.owner_id
                        or prior.instruction != row.instruction
                        or prior.session_key != row.session_key
                        or (row.followup_id and row.followup_id != prior.followup_id)
                        or prior.target_run_id != row.target_run_id
                        or prior.target_turn_id != row.target_turn_id
                        or prior.predecessor_turn_id != row.predecessor_turn_id
                        or prior.one_action_model_binding != row.one_action_model_binding
                    ):
                        raise ValueError("Conflicting routed action")
                    return prior, False
            if row.mode == "steer":
                followup = row.followup_id or uuid4().hex
                if any(r.followup_id == followup for r in rows):
                    raise ValueError("Duplicate followup")
                row = row.model_copy(update={"followup_id": followup})
            pending = [r for r in rows if r.status in _pending]
            if sum(r.owner_id == row.owner_id for r in pending) >= self.owner_limit:
                raise CapacityExceededError("owner")
            if sum(r.session_key == row.session_key for r in pending) >= self.session_limit:
                raise CapacityExceededError("session")
            snapshot = self._snapshot(row)
            # Merge the canonical event prefix (including direct input) with all
            # earlier routed positions. Withdrawal never renumbers another action.
            earlier = [r for r in rows if r.source_origin == row.source_origin]
            order = len(earlier) + (len(snapshot.events) if snapshot else 0) + 1
            row = row.model_copy(update={"order_index": order})
            if not snapshot:
                row = row.model_copy(update={"status": "rejected", "hold_reason": "origin_changed"})
            elif row.mode != "next_turn":
                row = row.model_copy(
                    update={"status": "unconfirmed", "hold_reason": "gate_pending"}
                )
            self._save([*rows, row])
            return row, snapshot is not None

    def enqueue_next_turn(
        self,
        *,
        action_id: str,
        session_key: str,
        owner_id: str,
        source_origin: SourceOrigin,
        instruction: str,
        payload_digest: str,
        predecessor_turn_id: str,
        one_action_model_binding: OneActionModelBinding | None = None,
        receipt_id: str | None = None,
    ) -> RoutedInputRecord:
        if not predecessor_turn_id:
            raise ValueError("Missing predecessor")
        return self._reserve(
            RoutedInputRecord(
                receipt_id=receipt_id or uuid4().hex,
                mode="next_turn",
                action_id=action_id,
                session_key=session_key,
                owner_id=owner_id,
                source_origin=source_origin,
                instruction=instruction,
                payload_digest=payload_digest,
                predecessor_turn_id=predecessor_turn_id,
                one_action_model_binding=one_action_model_binding,
            )
        )[0]

    async def submit_start(
        self,
        *,
        action_id: str,
        session_key: str,
        owner_id: str,
        source_origin: SourceOrigin,
        instruction: str,
        payload_digest: str,
        pre_release_gate: PreReleaseGate,
        one_action_model_binding: OneActionModelBinding | None = None,
        receipt_id: str | None = None,
    ) -> RoutedInputRecord:
        row, new = self._reserve(
            RoutedInputRecord(
                receipt_id=receipt_id or uuid4().hex,
                mode="start",
                action_id=action_id,
                session_key=session_key,
                owner_id=owner_id,
                source_origin=source_origin,
                instruction=instruction,
                payload_digest=payload_digest,
                one_action_model_binding=one_action_model_binding,
            )
        )
        return await self._authorize(row, pre_release_gate) if new else row

    async def submit_steer(
        self,
        *,
        action_id: str,
        session_key: str,
        owner_id: str,
        source_origin: SourceOrigin,
        instruction: str,
        payload_digest: str,
        pre_release_gate: PreReleaseGate,
        target_run_id: str,
        target_turn_id: str,
        followup_id: str | None = None,
        receipt_id: str | None = None,
    ) -> RoutedInputRecord:
        row, new = self._reserve(
            RoutedInputRecord(
                receipt_id=receipt_id or uuid4().hex,
                mode="steer",
                action_id=action_id,
                session_key=session_key,
                owner_id=owner_id,
                source_origin=source_origin,
                instruction=instruction,
                payload_digest=payload_digest,
                target_run_id=target_run_id,
                target_turn_id=target_turn_id,
                followup_id=followup_id,
            )
        )
        if not new:
            return row
        row = await self._authorize(row, pre_release_gate)
        if row.status != "authorized":
            return row
        assert self.deliver_steer is not None
        try:
            accepted = await self.deliver_steer(row)
        except BaseException:
            self._transition(row, "unconfirmed", "delivery_interrupted")
            raise
        if accepted is not True:
            return self._transition(row, "unconfirmed", "delivery_uncertain")
        return self.lookup_receipt(session_key, action_id) or row

    async def release_next_eligible(
        self,
        session_key: str,
        *,
        pre_release_gate: PreReleaseGate,
        settled_predecessor: str | None = None,
        direct_input_intervened: bool = False,
        stopped: bool = False,
    ) -> RoutedInputRecord | None:
        with self.backend.locked_session_files():
            rows = self._read()
            queued = [r for r in rows if r.session_key == session_key and r.status == "queued"]
            if not queued:
                return None
            row = queued[0]
            if stopped or direct_input_intervened:
                reason = "stopped" if stopped else "direct_input"
                now = datetime.now(UTC)
                for i, pending in enumerate(rows):
                    if pending.session_key == session_key and pending.status == "queued":
                        rows[i] = pending.model_copy(
                            update={"status": "held", "hold_reason": reason, "updated_at": now}
                        )
                self._save(rows)
                return next(r for r in rows if r.receipt_id == row.receipt_id)
            if any(
                r.session_key == session_key
                and r.mode != "steer"
                and r.status in ("authorized", "unconfirmed")
                for r in rows
            ):
                return None
            if settled_predecessor != row.predecessor_turn_id:
                return self._transition(row, "held", "unknown_settlement")
            row = self._transition(row, "unconfirmed", "gate_pending")
        return await self._authorize(row, pre_release_gate)

    def _blocked(self, row: RoutedInputRecord) -> str | None:
        snapshot = self._snapshot(row)
        if not snapshot:
            return "origin_changed"
        metadata = snapshot.header["metadata"]
        lease = metadata.get("execution_lease")
        if "execution_recovery_required" in metadata or (lease and lease.get("recovery_required")):
            return "unknown_effects"
        if row.mode == "steer":
            if (
                not lease
                or lease.get("run_id") != row.target_run_id
                or not row.target_turn_id
                or not self.active_steer
                or not self.deliver_steer
                or self.active_steer(row.session_key) != (row.target_run_id, row.target_turn_id)
            ):
                return "steer_unavailable"
            return None
        if (
            metadata.get("pending_user_turn")
            or metadata.get("pending_user_followups")
            or metadata.get("source_pending_followups")
            or (self.direct_pending and self.direct_pending(row))
        ):
            return "busy" if row.mode == "start" else "direct_input"
        if lease or any(
            r.action_id != row.action_id
            and r.mode != "steer"
            and r.status in ("authorized", "unconfirmed")
            for r in self.reconcile_session(row.session_key)
        ):
            return "busy"
        if row.mode == "next_turn":
            settled = verified_settled_turn_summary(
                metadata, state=snapshot.state, event_count=len(snapshot.events)
            )
            if (
                not settled
                or settled.turn_id != row.predecessor_turn_id
                or settled.disposition != "completed"
                or settled.event_count != len(snapshot.events)
            ):
                return "unclean_predecessor"
        return None

    def mark_uncertain(self, row: RoutedInputRecord) -> RoutedInputRecord:
        """Only an authorized row can become ambiguous; others keep their truth."""
        with self.backend.locked_session_files():
            current = self.lookup_receipt(row.session_key, row.action_id)
            if current is None or current.receipt_id != row.receipt_id:
                raise ValueError("Unknown routed receipt")
            if current.status != "authorized":
                return current
            return self._transition(current, "unconfirmed", "delivery_interrupted")

    async def _authorize(self, row: RoutedInputRecord, gate: PreReleaseGate) -> RoutedInputRecord:
        result = await self._gate_under_guard(row, gate)
        return result

    async def _gate_under_guard(
        self, row: RoutedInputRecord, gate: PreReleaseGate
    ) -> RoutedInputRecord:
        refusal: RoutedInputStatus = "held" if row.mode == "next_turn" else "rejected"
        guard = (
            nullcontext()
            if row.mode == "steer"
            else execution_lock_guard(self.backend, row.session_key)
        )
        try:
            with guard:
                if reason := self._blocked(row):
                    return self._transition(row, refusal, reason, expected_gate=row)
                try:
                    decision = await gate(row)
                except BaseException:
                    # The turn is woken only after the authorized transition below.
                    self._transition(row, "held", "gate_interrupted", expected_gate=row)
                    raise
                if not decision.allowed or decision.status != "authorized":
                    return self._transition(
                        row,
                        "held" if decision.status == "authorized" else decision.status,
                        decision.reason,
                        expected_gate=row,
                        review_flagged=decision.review_flagged,
                    )
                with self.backend.locked_session_files():
                    if reason := self._blocked(row):
                        return self._transition(row, refusal, reason, expected_gate=row)
                    snapshot = self._snapshot(row)
                    if not snapshot:
                        return self._transition(row, refusal, "origin_changed", expected_gate=row)
                    delivery_id = row.target_turn_id if row.mode == "steer" else "home_" + uuid4().hex
                    result = self._transition(
                        row,
                        "authorized",
                        expected_gate=row,
                        authorized_event_count=len(snapshot.events),
                        review_flagged=decision.review_flagged,
                        admitted_turn_id=delivery_id,
                    )
                if (result.status == "authorized" and result.mode != "steer"
                        and result.admitted_turn_id == delivery_id and self.wake_turn):
                    self.wake_turn(result)
                return result
        except ExecutionBusyError:
            return self._transition(row, refusal, "busy", expected_gate=row)
