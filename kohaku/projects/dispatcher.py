"""Order routed work against corrections without holding SQLite across queue calls."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import wraps
from typing import Any, Literal, ParamSpec, Protocol, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, PositiveInt, StrictBool

from kohaku.config.schema import Config
from kohaku.projects.checkout_overlap import Writer, WriterInventory, assess_checkout_overlap
from kohaku.projects.model_routing import ResolvedModelChoice, recheck_model_choice
from kohaku.projects.models import SourceOrigin, utc_now
from kohaku.projects.projection import ModelLocality
from kohaku.projects.protocols import SavedSourceReader
from kohaku.projects.receipts import (
    canonical_payload_digest,
    get_receipt_by_operation_id_in_tx,
    record_receipt_in_tx,
)
from kohaku.projects.store import WorkStore, WorkStoreError
from kohaku.session.input_attempt import InputAttemptSource
from kohaku.session.routed_queue import (
    MARKED_NOT_SENT,
    CapacityExceededError,
    DestinationRoutedQueue,
    PreReleaseDecision,
)

RoutedInputMode = Literal["start", "steer", "next_turn"]
RoutedInputStatus = Literal[
    "queued", "authorized", "consumed", "held", "rejected", "unconfirmed", "withdrawn"
]
DispatchStatusPayload = dict[str, Any]


@dataclass(frozen=True)
class DispatchCapabilities:
    start: bool = False
    steer: bool = False
    next_turn: bool = False


class RoutedInputRecord(Protocol):
    """Read-only subset of destination evidence used by Projects."""

    @property
    def action_id(self) -> str: ...
    @property
    def source_origin(self) -> InputAttemptSource: ...
    @property
    def one_action_model_binding(self) -> object: ...
    @property
    def instruction(self) -> str: ...
    @property
    def owner_id(self) -> str: ...
    @property
    def predecessor_turn_id(self) -> str | None: ...
    @property
    def target_run_id(self) -> str | None: ...
    @property
    def target_turn_id(self) -> str | None: ...
    @property
    def session_key(self) -> str: ...
    @property
    def mode(self) -> RoutedInputMode: ...
    @property
    def payload_digest(self) -> str: ...
    @property
    def status(self) -> RoutedInputStatus: ...
    @property
    def receipt_id(self) -> str | None: ...
    @property
    def admitted_turn_id(self) -> str | None: ...
    @property
    def followup_id(self) -> str | None: ...
    @property
    def hold_reason(self) -> str | None: ...


PreReleaseGate = Callable[[RoutedInputRecord], Awaitable[PreReleaseDecision]]


class DestinationQueueProtocol(Protocol):
    async def submit_start(
        self,
        *,
        action_id: str,
        session_key: str,
        owner_id: str,
        source_origin: InputAttemptSource,
        instruction: str,
        payload_digest: str,
        pre_release_gate: PreReleaseGate,
        one_action_model_binding: Any = None,
    ) -> RoutedInputRecord: ...
    async def submit_steer(
        self,
        *,
        action_id: str,
        session_key: str,
        owner_id: str,
        source_origin: InputAttemptSource,
        instruction: str,
        payload_digest: str,
        pre_release_gate: PreReleaseGate,
        target_run_id: str,
        target_turn_id: str,
    ) -> RoutedInputRecord: ...
    def enqueue_next_turn(
        self,
        *,
        action_id: str,
        session_key: str,
        owner_id: str,
        source_origin: InputAttemptSource,
        instruction: str,
        payload_digest: str,
        predecessor_turn_id: str,
        one_action_model_binding: Any = None,
    ) -> RoutedInputRecord: ...
    async def release_next_eligible(
        self, session_key: str, *, pre_release_gate: PreReleaseGate
    ) -> RoutedInputRecord | None: ...
    def withdraw_action(
        self, session_key: str, action_id: str, *, acknowledge_uncertain: bool = False
    ) -> RoutedInputRecord | None: ...
    def reconcile_session(self, session_key: str) -> object: ...
    def lookup_receipt(self, session_key: str, action_id: str) -> RoutedInputRecord | None: ...


class DispatchError(Exception):
    def __init__(self, code: str, detail: str | None = None):
        self.code = self.error_code = code
        self.status_code = 503 if code == "projects_unavailable" else 409
        super().__init__(detail or code)


P = ParamSpec("P")
T = TypeVar("T")


def _translate_store_errors(fn: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
    @wraps(fn)
    async def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
        try:
            return await fn(*args, **kwargs)
        except (sqlite3.Error, WorkStoreError) as exc:
            raise DispatchError("projects_unavailable") from exc

    return wrapped


class DispatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_min_length=1)
    operation_id: str
    project_id: str
    outcome_id: str | None = None
    step_id: str
    step_revision: PositiveInt
    assignment_id: str
    assignment_revision: PositiveInt
    mode: RoutedInputMode
    instruction: str
    required_inputs: dict[str, PositiveInt]
    expected_origin: SourceOrigin
    target_run_id: str | None = None
    target_turn_id: str | None = None
    predecessor_turn_id: str | None = None
    model_binding: ResolvedModelChoice | None = None
    requested_locality: ModelLocality | None = None
    allow_manual_overlap_override: StrictBool = False
    actor_id: str = "owner"


def _attempt(c: sqlite3.Connection, action: str) -> sqlite3.Row:
    row = c.execute("SELECT * FROM dispatch_attempts WHERE action_id=?", (action,)).fetchone()
    if row is None:
        raise DispatchError("origin_mismatch")
    return row


def _label(row: sqlite3.Row) -> str:
    status = row["status"]
    if status == "queued":
        predecessor = str(row["predecessor_turn_id"] or "…").replace("turn_", "turn ")
        return f"Queued after {predecessor}"
    if status == "authorized" and row["mode"] == "steer":
        return "Send pending"
    if status == "consumed":
        return "Guidance applied" if row["mode"] == "steer" else "Started"
    if status == "withdrawn" and row["hold_reason"] == MARKED_NOT_SENT:
        return "Marked not sent"
    return {
        "pending_claim": "Ready",
        "claimed": "Send pending",
        "authorized": "Start authorized · awaiting worker",
        "unconfirmed": "Delivery unconfirmed",
        "held": row["hold_reason"] or "Held",
        "withdrawn": "Withdrawn",
        "rejected": "Rejected",
    }[status]


def _evidence(record: RoutedInputRecord) -> str:
    return json.dumps(
        dict(
            receipt_id=record.receipt_id,
            admitted_turn_id=record.admitted_turn_id,
            followup_id=record.followup_id,
        )
    )


def _payload(row: sqlite3.Row, replayed: bool = False) -> DispatchStatusPayload:
    metadata = json.loads(row["result_json"])
    binding = json.loads(row["model_binding_json"] or "null")
    return dict(
        operation_id=row["operation_id"],
        replayed=replayed,
        action_id=row["action_id"],
        project_id=row["project_id"],
        assignment_id=row["assignment_id"],
        session_key=row["source_session_key"],
        mode=row["mode"],
        status=row["status"],
        delivery_label=_label(row),
        hold_reason=row["hold_reason"],
        review_flagged=bool(row["review_flagged"]),
        destination_label=metadata["destination_label"],
        model_label=f"{binding['preset']} ({binding['locality'].title()})"
        if binding
        else "Session model",
        overlap_warning=metadata["overlap_warning"],
        receipt=json.loads(row["destination_receipt_json"] or "null"),
    )


_SELECT = "SELECT d.*,r.result_json FROM dispatch_attempts d JOIN operation_receipts r USING(operation_id)"


def _view(c: sqlite3.Connection, action: str, replayed: bool = False) -> DispatchStatusPayload:
    return _payload(c.execute(_SELECT + " WHERE action_id=?", (action,)).fetchone(), replayed)


def _set(
    c: sqlite3.Connection,
    action: str,
    status: str,
    reason: str | None = None,
    evidence: str | None = None,
) -> None:
    c.execute(
        """UPDATE dispatch_attempts SET status=?,hold_reason=?,updated_at=?,
        destination_receipt_json=coalesce(?,destination_receipt_json) WHERE action_id=?""",
        (status, reason, utc_now().isoformat(), evidence, action),
    )


def _check(c: sqlite3.Connection, req: DispatchRequest) -> str:
    origin = req.expected_origin
    row = c.execute(
        """SELECT a.role FROM assignments a JOIN projects p ON p.id=a.project_id
        WHERE a.active AND NOT p.archived AND a.project_id=? AND a.id=? AND a.revision=?
        AND (a.outcome_id IS NULL OR a.outcome_id=?) AND a.store_identity=? AND a.session_key=?
        AND a.incarnation=? AND a.generation=?""",
        (
            req.project_id,
            req.assignment_id,
            req.assignment_revision,
            req.outcome_id,
            origin.store_identity,
            origin.session_key,
            origin.incarnation,
            origin.generation,
        ),
    ).fetchone()
    if not row:
        raise DispatchError("origin_mismatch", "Held · assignment changed")
    if (
        req.outcome_id
        and not c.execute(
            """SELECT 1 FROM outcomes WHERE project_id=? AND id=?
        AND disposition='open' AND NOT held""",
            (req.project_id, req.outcome_id),
        ).fetchone()
    ):
        raise DispatchError("stale_required_input", "Held · outcome unavailable")
    for subject, revision in req.required_inputs.items():
        latest = c.execute(
            """SELECT max(revision) FROM work_entries WHERE project_id=?
        AND kind='decision' AND subject=?""",
            (req.project_id, subject),
        ).fetchone()[0]
        if latest != revision:
            name = "budget" if subject == "budget_ceiling" else subject.replace("_", " ")
            raise DispatchError("stale_required_input", f"Held · {name} changed")
    return str(row[0])


def _siblings(c: sqlite3.Connection, assignment: str) -> set[str]:
    return {
        str(r[0])
        for r in c.execute("SELECT id FROM assignments WHERE active AND id<>?", (assignment,))
    }


def _wire_binding(binding: ResolvedModelChoice | None) -> dict[str, Any] | None:
    if binding is None:
        return None
    return binding.model_dump(
        mode="json",
        include={
            "preset",
            "provider",
            "model",
            "locality",
            "reasoning_effort",
            "config_fingerprint",
        },
    )


def _matches(row: sqlite3.Row, record: RoutedInputRecord) -> bool:
    return (
        row["action_id"] == record.action_id
        and row["payload_digest"] == record.payload_digest
        and row["source_session_key"] == record.session_key
        and row["mode"] == record.mode
        and row["actor_id"] == record.owner_id
        and row["instruction"] == record.instruction
        and record.source_origin
        == InputAttemptSource(
            row["source_store_identity"],
            row["source_session_key"],
            row["source_incarnation"],
            row["source_generation"],
        )
        and (record.mode != "next_turn" or record.predecessor_turn_id == row["predecessor_turn_id"])
        and (
            record.mode != "steer"
            or (record.target_run_id, record.target_turn_id)
            == (row["target_run_id"], row["target_turn_id"])
        )
    )


# Local placeholder written when no destination record was returned at all.
_RECEIPT_MISSING = "receipt_missing"

# Same predicate for the explicit correction hook and automatic correction flagging.
_FLAG = """UPDATE dispatch_attempts SET review_flagged=1,updated_at=?
    WHERE project_id=? AND status IN ('authorized','consumed','unconfirmed')
    AND NOT review_flagged AND EXISTS(SELECT 1 FROM json_each(required_inputs_json)
    WHERE key=? AND value<?)"""


class ProjectsDispatcher:
    def __init__(
        self,
        store: WorkStore,
        queue: DestinationQueueProtocol | DestinationRoutedQueue,
        *,
        capabilities: DispatchCapabilities = DispatchCapabilities(),
        writers: Callable[[], WriterInventory | Awaitable[WriterInventory]],
        source_reader: SavedSourceReader | None = None,
        on_queued: Callable[[str], None] | None = None,
        config: Config | None = None,
        gate_timeout: float = 10.0,
        active_model: Callable[[str, str], ResolvedModelChoice | None] | None = None,
    ):
        self.store = store
        self.queue = queue
        self.capabilities = capabilities
        self.writers = writers
        self.source_reader = source_reader
        self.on_queued = on_queued
        self.config = config
        self.gate_timeout = gate_timeout
        self.active_model = active_model

    def _validate(self, req: DispatchRequest) -> None:
        if not getattr(self.capabilities, req.mode):
            raise DispatchError("mode_disabled")
        if req.mode == "steer" and not (req.target_run_id and req.target_turn_id):
            raise DispatchError("steer_unavailable")
        if req.mode == "next_turn" and not req.predecessor_turn_id:
            raise DispatchError("origin_mismatch")
        if not req.instruction.strip():
            raise ValueError("An instruction is required")
        binding = req.model_binding
        if binding is None and req.requested_locality is None:
            return
        if (
            binding is not None
            and self.config
            and binding.scope == "this_action"
            and binding.matches_requested_locality
        ):
            result = recheck_model_choice(
                self.config, binding, requested_locality=req.requested_locality
            )
            current = result.current
            if (
                result.ok
                and current
                and (current.provider, current.model) == (binding.provider, binding.model)
            ):
                return
        raise DispatchError("model_binding_changed", "Held · model binding changed")

    def _check_steer_binding(self, req: DispatchRequest) -> None:
        if req.mode == "steer" and req.model_binding:
            assert req.target_run_id
            if not self.active_model or _wire_binding(
                self.active_model(req.expected_origin.session_key, req.target_run_id)
            ) != _wire_binding(req.model_binding):
                raise DispatchError("model_binding_changed", "Held · active model changed")

    async def _overlap(self, req: DispatchRequest, siblings: set[str]) -> str | None:
        if self.source_reader:
            meta = self.source_reader.read_saved_source_metadata(req.expected_origin.session_key)
            if (
                not meta
                or not req.expected_origin.same_origin(meta.state)
                or meta.recovery_required
            ):
                raise DispatchError("origin_mismatch")
        snapshot = self.writers()
        inventory = snapshot if isinstance(snapshot, WriterInventory) else await snapshot
        writers = [
            Writer(key, inventory.assignments.get(key), "assignment") for key in sorted(siblings)
        ]
        assessment = await asyncio.to_thread(
            assess_checkout_overlap,
            inventory.assignments.get(req.assignment_id),
            [*writers, *inventory.others],
            allow_manual_overlap_override=req.allow_manual_overlap_override,
        )
        if assessment.status == "refused_overlap":
            raise DispatchError("checkout_overlap_refused", "Held · checkout overlap")
        return " · ".join(assessment.warnings) or None

    @_translate_store_errors
    async def confirm_dispatch(self, **kwargs: Any) -> DispatchStatusPayload:
        binding = kwargs.get("model_binding")
        if isinstance(binding, dict):
            kwargs["model_binding"] = {
                "scope": "this_action",
                "locality_disclosure": "confirmed",
                **binding,
            }
        req = DispatchRequest.model_validate(kwargs)
        digest = canonical_payload_digest(req)
        action = "act_" + uuid4().hex
        origin = req.expected_origin

        def replay(c: sqlite3.Connection) -> DispatchStatusPayload | None:
            prior = get_receipt_by_operation_id_in_tx(c, req.operation_id)
            if prior is None:
                return None
            if (
                prior.operation_kind != "projects.dispatch.confirm"
                or prior.payload_digest != digest
            ):
                raise DispatchError("payload_conflict")
            return _view(c, prior.result["action_id"], True)

        prior = await self.store.run_read(replay)
        if prior:
            return prior
        self._validate(req)
        self._check_steer_binding(req)

        def inspect(c: sqlite3.Connection) -> set[str]:
            _check(c, req)
            return _siblings(c, req.assignment_id)

        siblings = await self.store.run_read(inspect)
        warning = await self._overlap(req, siblings)

        def reserve(c: sqlite3.Connection) -> DispatchStatusPayload | None:
            prior = replay(c)
            if prior:
                return prior
            role = _check(c, req)
            if siblings != _siblings(c, req.assignment_id):
                raise DispatchError("checkout_overlap_refused")
            now = utc_now().isoformat()
            cursor = c.execute(
                """INSERT INTO dispatch_attempts(action_id,operation_id,project_id,
                outcome_id,step_id,step_revision,assignment_id,assignment_revision,mode,actor_kind,
                actor_id,source_store_identity,source_session_key,source_incarnation,source_generation,
                target_run_id,target_turn_id,predecessor_turn_id,payload_digest,instruction,
                required_inputs_json,model_binding_json,status,created_at,updated_at)
                VALUES(?,?,?,?,?,?,?,?,?,'owner',?,?,?,?,?,?,?,?,?,?,?,?,'pending_claim',?,?)
                ON CONFLICT(project_id,step_id,step_revision) WHERE status NOT IN ('withdrawn','rejected')
                DO NOTHING""",
                (
                    action,
                    req.operation_id,
                    req.project_id,
                    req.outcome_id,
                    req.step_id,
                    req.step_revision,
                    req.assignment_id,
                    req.assignment_revision,
                    req.mode,
                    req.actor_id,
                    origin.store_identity,
                    origin.session_key,
                    origin.incarnation,
                    origin.generation,
                    req.target_run_id,
                    req.target_turn_id,
                    req.predecessor_turn_id,
                    digest,
                    req.instruction,
                    json.dumps(req.required_inputs),
                    req.model_binding.model_dump_json() if req.model_binding else None,
                    now,
                    now,
                ),
            )
            if not cursor.rowcount:
                raise DispatchError("duplicate_step_claim")
            record_receipt_in_tx(
                c,
                operation_id=req.operation_id,
                operation_kind="projects.dispatch.confirm",
                actor_kind="owner",
                actor_id=req.actor_id,
                project_id=req.project_id,
                origin=origin,
                payload_digest=digest,
                result=dict(
                    action_id=action,
                    destination_label=role,
                    overlap_warning=warning,
                    manual=req.allow_manual_overlap_override,
                    locality=req.requested_locality,
                ),
            )
            return None

        prior = await self.store.run_write(reserve)
        if prior:
            return prior

        def claim(c: sqlite3.Connection) -> bool:
            return bool(
                c.execute(
                    """UPDATE dispatch_attempts SET status='claimed',updated_at=?
                WHERE action_id=? AND status='pending_claim'""",
                    (utc_now().isoformat(), action),
                ).rowcount
            )

        if not await self.store.run_write(claim):
            return await self.store.run_read(lambda c: _view(c, action))
        args: dict[str, Any] = dict(
            action_id=action,
            session_key=origin.session_key,
            owner_id=req.actor_id,
            source_origin=InputAttemptSource(**origin.model_dump()),
            instruction=req.instruction,
            payload_digest=digest,
        )
        if req.mode != "steer":
            args["one_action_model_binding"] = _wire_binding(req.model_binding)
        try:
            if req.mode == "next_turn":
                assert req.predecessor_turn_id
                record = await asyncio.to_thread(
                    self.queue.enqueue_next_turn,
                    **args,
                    predecessor_turn_id=req.predecessor_turn_id,
                )
            elif req.mode == "start":
                record = await self.queue.submit_start(
                    **args, pre_release_gate=self.pre_release_gate
                )
            else:
                assert req.target_run_id and req.target_turn_id
                record = await self.queue.submit_steer(
                    **args,
                    target_run_id=req.target_run_id,
                    target_turn_id=req.target_turn_id,
                    pre_release_gate=self.pre_release_gate,
                )
        except (OSError, ValueError):
            record = None
        except asyncio.CancelledError:
            await self._merge(action, None)
            raise
        except Exception as exc:
            if isinstance(exc, CapacityExceededError):
                await self.store.run_write(
                    lambda c: _set(c, action, "rejected", "capacity_exceeded")
                )
                raise DispatchError("capacity_exceeded") from exc
            await self._merge(action, None)
            raise
        result = await self._merge(action, record)
        if result["status"] == "queued" and self.on_queued:
            self.on_queued(origin.session_key)
        if result["status"] == "rejected":
            code = {
                "busy": "worker_busy",
                "origin_changed": "origin_mismatch",
                "steer_unavailable": "steer_unavailable",
            }.get(result["hold_reason"])
            if code:
                raise DispatchError(code)
        return result

    async def pre_release_gate(self, record: RoutedInputRecord) -> PreReleaseDecision:
        # A refused or failed gate means the destination never woke the turn: hold
        # it. An authorization that committed after the timeout is revoked here,
        # so it can only be released again through a fresh owner confirmation.
        try:
            async with asyncio.timeout(self.gate_timeout):
                return await self._authorize(record)
        except (WorkStoreError, sqlite3.Error):
            reason = "Held · Projects unavailable"
            await self._hold_failed_gate(record.action_id, reason)
            return PreReleaseDecision(False, "held", reason)
        except asyncio.CancelledError:
            await self._hold_failed_gate(record.action_id, "Held · authorization interrupted")
            raise
        except OSError:
            reason = "Held · authorization timed out"
            await self._hold_failed_gate(record.action_id, reason)
            return PreReleaseDecision(False, "held", reason)

    async def _hold_failed_gate(self, action: str, reason: str) -> None:
        def hold(c: sqlite3.Connection) -> None:
            c.execute(
                """UPDATE dispatch_attempts SET status='held',hold_reason=?,updated_at=?
                WHERE action_id=? AND status IN ('claimed','queued','authorized')""",
                (reason, utc_now().isoformat(), action),
            )

        # Serialized behind any authorization still committing in its thread. If
        # Projects stays unavailable, startup reconciliation adopts the held receipt.
        try:
            await self.store.run_write(hold)
        except (WorkStoreError, sqlite3.Error, OSError):
            pass

    async def _authorize(self, record: RoutedInputRecord) -> PreReleaseDecision:
        action = record.action_id

        def snapshot(c: sqlite3.Connection) -> tuple[DispatchRequest, set[str]]:
            row = c.execute(_SELECT + " WHERE action_id=?", (action,)).fetchone()
            if not row:
                raise DispatchError("origin_mismatch")
            if not _matches(row, record):
                raise DispatchError("payload_conflict")
            prior = json.loads(row["destination_receipt_json"] or "{}")
            if (
                record.status not in ("queued", "unconfirmed")
                or not record.receipt_id
                or (record.status == "unconfirmed" and record.hold_reason != "gate_pending")
                or prior.get("receipt_id", record.receipt_id) != record.receipt_id
            ):
                raise DispatchError("payload_conflict")
            meta = json.loads(row["result_json"])
            req = DispatchRequest.model_validate(
                {
                    **dict(
                        (k, row[k])
                        for k in (
                            "operation_id",
                            "project_id",
                            "outcome_id",
                            "step_id",
                            "step_revision",
                            "assignment_id",
                            "assignment_revision",
                            "mode",
                            "instruction",
                            "target_run_id",
                            "target_turn_id",
                            "predecessor_turn_id",
                            "actor_id",
                        )
                    ),
                    "expected_origin": {
                        k: row["source_" + k]
                        for k in ("session_key", "incarnation", "generation", "store_identity")
                    },
                    "model_binding": json.loads(row["model_binding_json"] or "null"),
                    "required_inputs": json.loads(row["required_inputs_json"]),
                    "allow_manual_overlap_override": meta["manual"],
                    "requested_locality": meta["locality"],
                }
            )
            actual = record.one_action_model_binding
            if isinstance(actual, BaseModel):
                actual = actual.model_dump(mode="json")
            if req.mode != "steer" and actual != _wire_binding(req.model_binding):
                raise DispatchError("payload_conflict")
            if canonical_payload_digest(req) != record.payload_digest:
                raise DispatchError("payload_conflict")
            return req, _siblings(c, req.assignment_id)

        try:
            req, siblings = await self.store.run_read(snapshot)
        except DispatchError as exc:
            if exc.code == "payload_conflict":
                await self._merge(action, None)
                return PreReleaseDecision(False, "unconfirmed", "Delivery unconfirmed")
            return PreReleaseDecision(False, "rejected", str(exc))
        blocked = None
        try:
            self._check_steer_binding(req)
            await self._overlap(req, siblings)
        except DispatchError as exc:
            blocked = str(exc)

        def authorize(c: sqlite3.Connection) -> PreReleaseDecision:
            row = _attempt(c, action)
            if _matches(row, record) and row["status"] in ("withdrawn", "rejected"):
                return PreReleaseDecision(False, "rejected", row["hold_reason"] or "Withdrawn")
            if _matches(row, record) and row["status"] == "held":
                return PreReleaseDecision(
                    False, "held", row["hold_reason"], bool(row["review_flagged"])
                )
            if not _matches(row, record) or row["status"] == "consumed":
                return PreReleaseDecision(
                    False, "unconfirmed", row["hold_reason"], bool(row["review_flagged"])
                )
            if row["status"] not in ("claimed", "queued"):
                # Refused here, so the destination never wakes it: hold, never retry.
                reason = "Held · delivery state changed"
                _set(c, action, "held", reason)
                return PreReleaseDecision(False, "held", reason, bool(row["review_flagged"]))
            try:
                fresh, active = snapshot(c)
                _check(c, fresh)
                self._validate(fresh)
                if blocked:
                    raise DispatchError("stale_required_input", blocked)
                if siblings != active:
                    raise DispatchError("checkout_overlap_refused", "Held · checkout overlap")
            except DispatchError as exc:
                _set(c, action, "held", str(exc))
                return PreReleaseDecision(False, "held", str(exc))
            # Corrections are written by a separate service, including after
            # restart. Install the observer before the first authorization so
            # its flag commits with the new decision even if the host crashes.
            c.execute("""CREATE TRIGGER IF NOT EXISTS dispatch_review_on_decision
                AFTER INSERT ON work_entries WHEN NEW.kind='decision'
                BEGIN
                    UPDATE dispatch_attempts SET review_flagged=1,updated_at=NEW.created_at
                    WHERE project_id=NEW.project_id AND NOT review_flagged
                    AND status IN ('authorized','consumed','unconfirmed')
                    AND EXISTS(SELECT 1 FROM json_each(required_inputs_json)
                        WHERE key=NEW.subject AND value<NEW.revision);
                END""")
            _set(c, action, "authorized")
            return PreReleaseDecision(True, "authorized")

        return await self.store.run_write(authorize)

    @_translate_store_errors
    async def flag_post_authorization_corrections(
        self, project_id: str, subject: str, new_revision: int
    ) -> int:
        return await self.store.run_write(
            lambda c: (
                c.execute(
                    _FLAG, (utc_now().isoformat(), project_id, subject, new_revision)
                ).rowcount
            )
        )

    async def _merge(
        self, action: str, record: RoutedInputRecord | None, *, expected_update: str | None = None
    ) -> DispatchStatusPayload:
        def merge(c: sqlite3.Connection) -> DispatchStatusPayload:
            row = _attempt(c, action)
            old = row["status"]
            if old in ("consumed", "withdrawn", "rejected") or (
                expected_update and row["updated_at"] != expected_update
            ):
                return _view(c, action)
            verified = bool(record and record.receipt_id and _matches(row, record))
            if old == "held":
                # A hold never wakes anything. Only a terminal destination receipt
                # (owner withdrawal or refusal) moves it on.
                if record and verified and record.status in ("withdrawn", "rejected"):
                    _set(c, action, record.status, record.hold_reason, _evidence(record))
                return _view(c, action)
            if not record:
                # Lost acknowledgement: only the destination receipt can settle it.
                _set(c, action, "unconfirmed", _RECEIPT_MISSING)
            elif not verified:
                _set(c, action, "unconfirmed")
            elif record.status == "queued" and record.mode != "next_turn":
                _set(c, action, "unconfirmed")
            elif record.status == "queued" and not (
                old in ("pending_claim", "claimed")
                or (old == "unconfirmed" and row["hold_reason"] == _RECEIPT_MISSING)
            ):
                # Status is monotonic: a late queued receipt never moves a row back
                # from authorized or destination-reported unconfirmed.
                return _view(c, action)
            else:
                _set(c, action, record.status, record.hold_reason, _evidence(record))
            return _view(c, action)

        return await self.store.run_write(merge)

    async def hold_abandoned_reservations(self) -> None:
        """Startup only. No claim was committed, so no submission was possible."""

        def hold(c: sqlite3.Connection) -> None:
            c.execute(
                """UPDATE dispatch_attempts SET status='held', hold_reason=?,
                updated_at=? WHERE status='pending_claim'""",
                ("Held · interrupted before claim", utc_now().isoformat()),
            )

        await self.store.run_write(hold)

    async def record_destination(self, record: RoutedInputRecord) -> None:
        await self._merge(record.action_id, record)

    async def _close_unadmitted(
        self,
        action: str,
        status: str,
        reason: str | None,
        *,
        expected_update: str | None = None,
    ) -> DispatchStatusPayload:
        """Close an attempt the destination verifiably holds no receipt for."""

        def close(c: sqlite3.Connection) -> DispatchStatusPayload:
            row = _attempt(c, action)
            if row["status"] not in ("consumed", "withdrawn", "rejected") and (
                not expected_update or row["updated_at"] == expected_update
            ):
                _set(c, action, status, reason)
            return _view(c, action)

        return await self.store.run_write(close)

    @_translate_store_errors
    async def reconcile_all_pending(self) -> list[DispatchStatusPayload]:
        """Startup only, before any new confirmation can reach the destination."""
        rows: list[sqlite3.Row] = await self.store.run_read(
            lambda c: c.execute("""SELECT * FROM dispatch_attempts
            WHERE status IN ('claimed','queued','authorized','unconfirmed')""").fetchall()
        )
        results: list[DispatchStatusPayload] = []
        for row in rows:
            session, action = row["source_session_key"], row["action_id"]
            try:
                await asyncio.to_thread(self.queue.reconcile_session, session)
                record = await asyncio.to_thread(self.queue.lookup_receipt, session, action)
                absent = record is None
            except (OSError, ValueError):
                record, absent = None, False
            if (
                absent
                and row["status"] in ("claimed", "unconfirmed")
                and row["destination_receipt_json"] is None
            ):
                # The destination ledger (read under its session lock) never admitted
                # this attempt, so nothing can wake it: release the step claim.
                results.append(
                    await self._close_unadmitted(
                        action,
                        "rejected",
                        "Not admitted · interrupted before delivery",
                        expected_update=row["updated_at"],
                    )
                )
                continue
            results.append(await self._merge(action, record, expected_update=row["updated_at"]))
        return results

    @_translate_store_errors
    async def withdraw_dispatch(
        self,
        *,
        operation_id: str,
        project_id: str,
        action_id: str,
        actor_id: str = "owner",
        acknowledge_uncertain: bool = False,
    ) -> DispatchStatusPayload:
        """Withdraw a never-admitted attempt, or close an ambiguous one by owner choice.

        ``acknowledge_uncertain`` records "not delivered, do not resend" for an
        unconfirmed attempt. It is terminal, releases the session and the step
        claim, and is never replayed. It cannot cancel an authorized or consumed
        attempt.
        """
        parts = [project_id, action_id, actor_id]
        if acknowledge_uncertain:
            parts.append("acknowledge_uncertain")
        digest = canonical_payload_digest(parts)

        def withdraw(c: sqlite3.Connection) -> tuple[bool, bool, str]:
            row = _attempt(c, action_id)
            if row["project_id"] != project_id or row["actor_id"] != actor_id:
                raise DispatchError("origin_mismatch")
            prior = get_receipt_by_operation_id_in_tx(c, operation_id)
            if prior:
                if (
                    prior.operation_kind != "projects.dispatch.withdraw"
                    or prior.payload_digest != digest
                ):
                    raise DispatchError("payload_conflict")
                return True, prior.result["before"], row["source_session_key"]
            before = row["status"] == "pending_claim"
            if before:
                _set(c, action_id, "withdrawn")
            record_receipt_in_tx(
                c,
                operation_id=operation_id,
                operation_kind="projects.dispatch.withdraw",
                project_id=project_id,
                actor_kind="owner",
                actor_id=actor_id,
                payload_digest=digest,
                result={
                    "before": before,
                    "action_id": action_id,
                    "acknowledge_uncertain": acknowledge_uncertain,
                },
            )
            return False, before, row["source_session_key"]

        replayed, before, session = await self.store.run_write(withdraw)
        if not before and not replayed:
            try:
                record = await asyncio.to_thread(
                    self.queue.withdraw_action,
                    session,
                    action_id,
                    acknowledge_uncertain=acknowledge_uncertain,
                )
                absent = record is None
            except (OSError, ValueError):
                record, absent = None, False
            status = await self.store.run_read(lambda c: str(_attempt(c, action_id)["status"]))
            if absent and (acknowledge_uncertain or status in ("held", "claimed")):
                # No destination receipt exists, so nothing can wake this attempt. An
                # in-flight confirmation that reserves later is refused at its gate.
                result = await self._close_unadmitted(
                    action_id,
                    "withdrawn",
                    MARKED_NOT_SENT if acknowledge_uncertain else None,
                )
            else:
                result = await self._merge(action_id, record)
        else:
            result = await self.store.run_read(lambda c: _view(c, action_id))
        return dict(
            operation_id=operation_id,
            replayed=replayed,
            action_id=action_id,
            status=result["status"],
            withdrawn_before_claim=before,
            reconciliation_requested=not before,
            delivery_label=result["delivery_label"],
        )

    @_translate_store_errors
    async def list_active_dispatches(self, project_id: str) -> list[DispatchStatusPayload]:
        return await self.store.run_read(
            lambda c: [
                _payload(row)
                for row in c.execute(
                    _SELECT
                    + " WHERE d.project_id=? AND d.status NOT IN ('withdrawn','rejected') ORDER BY d.created_at",
                    (project_id,),
                )
            ]
        )
