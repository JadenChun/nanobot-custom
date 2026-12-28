"""Order routed work against corrections without holding SQLite across queue calls."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from functools import wraps
from typing import Any, Literal, ParamSpec, Protocol, TypeVar
from uuid import uuid4

from loguru import logger
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    StrictBool,
    TypeAdapter,
    field_validator,
)

from kohaku.config.schema import Config
from kohaku.projects.approval_policy import HomeApprovalPolicy
from kohaku.projects.checkout_overlap import (
    CheckoutOverlapAssessment,
    WriterInventory,
    assess_checkout_overlap,
)
from kohaku.projects.model_routing import ResolvedModelChoice, recheck_model_choice
from kohaku.projects.models import SourceOrigin, utc_now
from kohaku.projects.projection import ModelLocality
from kohaku.projects.protocols import SavedSourceReader, SavedSourceStateLike
from kohaku.projects.receipts import (
    canonical_payload_digest,
    get_receipt_by_operation_id_in_tx,
    record_receipt_in_tx,
)
from kohaku.projects.request_limits import origin_field_error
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
    auto_approve: bool = False


@dataclass(frozen=True)
class HomeConsent:
    automatic: bool
    full_access: bool


def _renew_consent(c: sqlite3.Connection, req: DispatchRequest, action: str, full: bool) -> None:
    """A new id ensures a delayed second click cannot approve changed access."""
    prior = c.execute("SELECT * FROM work_proposals WHERE id=?", (req.step_id,)).fetchone()
    if not prior:
        return
    key = "prop_" + uuid4().hex
    payload = json.loads(prior["payload"])
    payload.update(
        proposal_id=key, step_id=key, held_action=action, full_access=full,
        mode="reuse_idle", timing="after", expected_origin=req.expected_origin.model_dump(),
        destination_assignment_id=req.assignment_id, destination_session_key=req.expected_origin.session_key,
        assignment_revision=req.assignment_revision, step_revision=1, workspace_conflict=None,
        target_turn_id=None, target_run_id=None, predecessor_turn_id=None, start_revision=None,
        warnings=["Full access or unknown access. Review before sending." if full else
                  "Automatic approval was turned off. Review before sending."],
    )
    c.execute("""INSERT INTO work_proposals(id,project_id,source,payload,state,expires_at)
                 VALUES(?,?,?,?,'pending',unixepoch()+86400)""",
              (key, req.project_id, prior["source"], json.dumps(payload)))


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
        receipt_id: str | None = None,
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
        receipt_id: str | None = None,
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
        receipt_id: str | None = None,
        one_action_model_binding: Any = None,
    ) -> RoutedInputRecord: ...
    async def release_next_eligible(
        self, session_key: str, *, pre_release_gate: PreReleaseGate
    ) -> RoutedInputRecord | None: ...
    def withdraw_action(
        self, session_key: str, action_id: str, *, acknowledge_uncertain: bool = False
    ) -> RoutedInputRecord | None: ...
    def snapshot_records(self) -> list[RoutedInputRecord]: ...
    def reconcile_session(self, session_key: str) -> object: ...
    def lookup_receipt(self, session_key: str, action_id: str) -> RoutedInputRecord | None: ...


class DispatchError(Exception):
    def __init__(self, code: str, detail: str | None = None):
        self.code = self.error_code = code
        self.status_code = 503 if code == "projects_unavailable" else 409
        super().__init__(detail or code)


class WorkspaceConflictError(DispatchError):
    def __init__(self, assessment: CheckoutOverlapAssessment):
        super().__init__("checkout_overlap_refused", "Held · checkout overlap")
        self.assessment = assessment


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
    operation_id: str = Field(max_length=128)
    project_id: str | None = Field(max_length=128)
    step_id: str = Field(max_length=128)
    step_revision: PositiveInt
    assignment_id: str = Field(max_length=128)
    assignment_revision: PositiveInt
    mode: RoutedInputMode
    instruction: str = Field(max_length=16_384)
    expected_origin: SourceOrigin
    target_run_id: str | None = Field(default=None, max_length=128)
    target_turn_id: str | None = Field(default=None, max_length=128)
    predecessor_turn_id: str | None = Field(default=None, max_length=128)
    model_binding: ResolvedModelChoice | None = None
    requested_locality: ModelLocality | None = None
    allow_manual_overlap_override: StrictBool = False
    actor_id: str = Field(default="owner", max_length=128)

    @field_validator("expected_origin")
    @classmethod
    def _bound_origin(cls, origin: SourceOrigin) -> SourceOrigin:
        # SourceOrigin is also a stored record: constrain only the client request.
        if message := origin_field_error(origin.model_dump(), label="expected_origin"):
            raise ValueError(message)
        return origin

    @field_validator("model_binding")
    @classmethod
    def _bound_binding(cls, choice: ResolvedModelChoice | None) -> ResolvedModelChoice | None:
        if choice is not None:
            for field, maximum in (
                ("preset", 128), ("provider", 128), ("model", 512),
                ("reasoning_effort", 128), ("config_fingerprint", 128),
                ("locality_disclosure", 4096),
            ):
                value: str | None = getattr(choice, field)
                if value is not None and len(value) > maximum:
                    raise ValueError(f"model_binding.{field} allows at most {maximum} characters")
        return choice


def _attempt(c: sqlite3.Connection, action: str) -> sqlite3.Row:
    row = c.execute("SELECT * FROM dispatch_attempts WHERE action_id=?", (action,)).fetchone()
    if row is None:
        raise DispatchError("origin_mismatch")
    return row


def _label(row: dict[str, Any]) -> str:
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


def _payload(
    row: sqlite3.Row, record: RoutedInputRecord | None, *, readable: bool = True,
    mismatch: bool = False, replayed: bool = False,
) -> DispatchStatusPayload:
    metadata = json.loads(row["result_json"])
    binding = json.loads(row["model_binding_json"] or "null")
    status, reason, receipt = row["status"], row["hold_reason"], None
    # A closed quarantine is a source-only owner exit. Never rewrite its suspect receipt.
    closed = row["claim_state"] == "released" and status in ("withdrawn", "rejected")
    if row["receipt_check"] == "quarantined" or mismatch:
        if not closed:
            status, reason = "unconfirmed", "receipt_mismatch"
    elif row["receipt_check"] == "pending" or not readable:
        status, reason = "unconfirmed", "receipt_mismatch" if mismatch else _RECEIPT_MISSING
    elif record:
        status, reason = record.status, record.hold_reason
        receipt = dict(receipt_id=record.receipt_id, admitted_turn_id=record.admitted_turn_id,
                       followup_id=record.followup_id)
    elif (status == "held" and reason != "Held · interrupted before claim") or status == "claimed" or status not in (
        "pending_claim", "held", "withdrawn", "rejected",
    ):
        status, reason = "unconfirmed", _RECEIPT_MISSING
    label_row = dict(row, status=status, hold_reason=reason)
    return dict(
        operation_id=row["operation_id"], replayed=replayed, action_id=row["action_id"],
        project_id=row["project_id"], assignment_id=row["assignment_id"],
        session_key=row["source_session_key"], mode=row["mode"], status=status,
        delivery_label=_label(label_row), hold_reason=reason,
        destination_label=metadata["destination_label"],
        model_label=f"{binding['preset']} ({binding['locality'].title()})" if binding else "Session model",
        overlap_warning=metadata["overlap_warning"], receipt=receipt,
    )


DISPATCH_SELECT = (
    "SELECT d.*,r.result_json,r.project_id AS sent_project_id "
    "FROM dispatch_attempts d JOIN operation_receipts r USING(operation_id)"
)


def _source_hold(c: sqlite3.Connection, action: str, reason: str) -> None:
    c.execute(
        """UPDATE dispatch_attempts SET status='held',hold_reason=?,updated_at=?
        WHERE action_id=? AND claim_state='active' AND status IN ('pending_claim','claimed')""",
        (reason, utc_now().isoformat(), action),
    )


def _request(row: sqlite3.Row) -> DispatchRequest:
    meta = json.loads(row["result_json"])
    return DispatchRequest.model_validate({
        # The destination ledger digests the request as sent. A chat that joined a Project
        # afterwards moves its sends, but they were sent without one.
        "project_id": row["project_id"] if row["sent_project_id"] is not None else None,
        **{k: row[k] for k in (
            "operation_id", "step_id", "step_revision",
            "assignment_id", "assignment_revision", "mode", "instruction", "target_run_id",
            "target_turn_id", "predecessor_turn_id", "actor_id",
        )},
        "expected_origin": {k: row["source_" + k] for k in (
            "session_key", "incarnation", "generation", "store_identity",
        )},
        "model_binding": json.loads(row["model_binding_json"] or "null"),
        "allow_manual_overlap_override": meta["manual"], "requested_locality": meta["locality"],
    })


def verified_record(
    row: sqlite3.Row, records: Sequence[RoutedInputRecord], *, legacy: bool = False,
) -> tuple[RoutedInputRecord | None, bool]:
    """Validate the complete binding, not just a caller-supplied action or digest."""
    candidates = [r for r in records if r.action_id == row["action_id"] or (
        row["receipt_id"] is not None and r.receipt_id == row["receipt_id"]
    )]
    try:
        old = TypeAdapter(dict[str, str | None]).validate_json(
            row["destination_receipt_json"], strict=True,
        ) if legacy and row["destination_receipt_json"] else None
        if old is not None and (not old.get("receipt_id") or not old.keys() <= {
            "receipt_id", "admitted_turn_id", "followup_id",
        }):
            return None, True
        if not candidates:
            return None, bool(old)
        if len(candidates) != 1 or row["status"] == "pending_claim":
            return None, True
        record = candidates[0]
        if sum(r.receipt_id == record.receipt_id for r in records) != 1:
            return None, True
        if not record.receipt_id or not _matches(row, record):
            return None, True
        if row["receipt_id"] is not None and row["receipt_id"] != record.receipt_id:
            return None, True
        if old is not None and any(
            old.get(k) is not None and old[k] != getattr(record, k)
            for k in ("receipt_id", "admitted_turn_id", "followup_id")
        ):
            return None, True
        req = _request(row)
        payload = req.model_dump(mode="json")
        if row["v11_request_fields"] is not None:
            fields = json.loads(row["v11_request_fields"])
            payload["outcome_id"] = fields["outcome_id"]
            payload["required_inputs"] = fields["required_inputs"]
        actual = record.one_action_model_binding
        if isinstance(actual, BaseModel):
            actual = actual.model_dump(mode="json")
        if (req.mode == "steer" and actual is not None) or (
            req.mode != "steer" and actual != _wire_binding(req.model_binding)
        ) or (
            canonical_payload_digest(payload) != record.payload_digest
        ):
            return None, True
        return record, False
    except (ValueError, TypeError, KeyError):
        return None, True


def release_verified_claim(
    c: sqlite3.Connection, row: sqlite3.Row, record: RoutedInputRecord | None,
) -> None:
    if (record is None or record.status not in ("withdrawn", "rejected")
            or row["receipt_check"] != "verified" or not _matches(row, record)
            or row["receipt_id"] != record.receipt_id):
        return
    c.execute(
        """UPDATE dispatch_attempts SET claim_state='released',updated_at=?
        WHERE action_id=? AND claim_state='active' AND receipt_check='verified'
        AND receipt_id=? AND payload_digest=? AND updated_at=?""",
        (utc_now().isoformat(), row["action_id"], record.receipt_id,
         record.payload_digest, row["updated_at"]),
    )


def _check(c: sqlite3.Connection, req: DispatchRequest) -> str:
    origin = req.expected_origin
    row = c.execute(
        """SELECT a.role FROM assignments a LEFT JOIN projects p ON p.id=a.project_id
        WHERE a.active AND (a.project_id IS NULL OR (p.id IS NOT NULL AND NOT p.archived))
        AND a.project_id IS ? AND a.id=? AND a.revision=?
        AND a.store_identity=? AND a.session_key=?
        AND a.incarnation=? AND a.generation=?""",
        (
            req.project_id,
            req.assignment_id,
            req.assignment_revision,
            origin.store_identity,
            origin.session_key,
            origin.incarnation,
            origin.generation,
        ),
    ).fetchone()
    if not row:
        raise DispatchError("origin_mismatch", "Held · assignment changed")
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

class ProjectsDispatcher:
    def __init__(
        self,
        store: WorkStore,
        queue: DestinationQueueProtocol | DestinationRoutedQueue,
        *,
        capabilities: DispatchCapabilities = DispatchCapabilities(True, True, True),
        approval: HomeApprovalPolicy | None = None,
        writers: Callable[[], WriterInventory | Awaitable[WriterInventory]],
        source_reader: SavedSourceReader | None = None,
        on_queued: Callable[[str], None] | None = None,
        config: Config | None = None,
        gate_timeout: float = 10.0,
        active_model: Callable[[str, str], ResolvedModelChoice | None] | None = None,
        settle_interrupted: Callable[[SavedSourceStateLike], Awaitable[bool]] | None = None,
    ):
        self.store = store
        self.queue = queue
        self.capabilities = capabilities
        self.approval = approval
        self.writers = writers
        self.source_reader = source_reader
        self.on_queued = on_queued
        self.config = config
        self.gate_timeout = gate_timeout
        self.active_model = active_model
        self.settle_interrupted = settle_interrupted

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

    async def _overlap(
        self,
        req: DispatchRequest,
        siblings: set[str],
        *,
        allow_interrupted_settle: bool = False,
        confirmed_scope: str | None = None,
    ) -> CheckoutOverlapAssessment:
        if self.source_reader:
            meta = self.source_reader.read_saved_source_metadata(req.expected_origin.session_key)
            if not meta or not req.expected_origin.same_origin(meta.state):
                raise DispatchError("origin_mismatch")
            if meta.recovery_required:
                if not (allow_interrupted_settle and req.mode == "start"
                        and self.settle_interrupted and not meta.has_execution_lease):
                    raise DispatchError("origin_mismatch")
        snapshot = self.writers()
        inventory = snapshot if isinstance(snapshot, WriterInventory) else await snapshot
        assessment = await asyncio.to_thread(
            assess_checkout_overlap,
            inventory.assignments.get(req.assignment_id),
            inventory.writers_for(siblings),
            allow_manual_overlap_override=req.allow_manual_overlap_override,
        )
        if assessment.status == "refused_overlap" or (
            assessment.status == "warning" and confirmed_scope is not None
            and assessment.signature != confirmed_scope
        ):
            raise WorkspaceConflictError(assessment)
        return assessment

    @_translate_store_errors
    async def confirm_dispatch(
        self, *, expected_start_revision: int | None = None,
        confirmed_scope: str | None = None, home_consent: HomeConsent | None = None, **kwargs: Any
    ) -> DispatchStatusPayload:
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

        def replay(c: sqlite3.Connection) -> str | None:
            prior = get_receipt_by_operation_id_in_tx(c, req.operation_id)
            if prior is None:
                return None
            if (
                prior.operation_kind != "projects.dispatch.confirm"
                or prior.payload_digest != digest
            ):
                raise DispatchError("payload_conflict")
            return str(prior.result["action_id"])

        prior = await self.store.run_read(replay)
        if prior:
            return await self._view(prior, replayed=True)
        if await self.store.run_read(lambda c: c.execute(
            "SELECT 1 FROM dispatch_attempts WHERE receipt_check='pending' LIMIT 1",
        ).fetchone() is not None):
            raise DispatchError("projects_unavailable", "Dispatch receipts require startup verification")
        self._validate(req)
        self._check_steer_binding(req)

        def inspect(c: sqlite3.Connection) -> set[str]:
            _check(c, req)
            return _siblings(c, req.assignment_id)

        siblings = await self.store.run_read(inspect)
        start_state = None
        if req.mode == "start" and self.source_reader:
            saved = self.source_reader.read_saved_source_metadata(origin.session_key)
            if not saved or (expected_start_revision is not None
                             and saved.state.revision != expected_start_revision):
                raise DispatchError("origin_mismatch")
            start_state = saved.state
        overlap = await self._overlap(
            req, siblings, allow_interrupted_settle=True, confirmed_scope=confirmed_scope,
        )

        # Reconcile only this requested step before attempting the partial-index insert.
        step_rows = await self.store.run_read(lambda c: c.execute(
            DISPATCH_SELECT + " WHERE d.project_id IS ? AND d.step_id=? AND d.step_revision=? AND d.claim_state='active'",
            (req.project_id, req.step_id, req.step_revision),
        ).fetchall())
        if step_rows:
            await self._resolve(step_rows)
        receipt_id = uuid4().hex

        def reserve(c: sqlite3.Connection) -> str | None:
            prior = replay(c)
            if prior:
                return prior
            role = _check(c, req)
            if siblings != _siblings(c, req.assignment_id):
                raise DispatchError("checkout_overlap_refused")
            now = utc_now().isoformat()
            cursor = c.execute(
                """INSERT INTO dispatch_attempts(action_id,operation_id,project_id,
                step_id,step_revision,assignment_id,assignment_revision,mode,actor_kind,
                actor_id,source_store_identity,source_session_key,source_incarnation,source_generation,
                target_run_id,target_turn_id,predecessor_turn_id,payload_digest,instruction,
                model_binding_json,status,created_at,updated_at,claim_state,receipt_id,receipt_check)
                VALUES(?,?,?,?,?,?,?,?,'owner',?,?,?,?,?,?,?,?,?,?,?,'pending_claim',?,?,'active',?,'verified')
                ON CONFLICT(ifnull(project_id,''),step_id,step_revision) WHERE claim_state = 'active' DO NOTHING""",
                (
                    action,
                    req.operation_id,
                    req.project_id,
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
                    req.model_binding.model_dump_json() if req.model_binding else None,
                    now,
                    now,
                    receipt_id,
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
                    overlap_warning=" · ".join(overlap.warnings) or None,
                    overlap_scope=overlap.signature,
                    manual=req.allow_manual_overlap_override,
                    locality=req.requested_locality,
                    automatic=home_consent.automatic if home_consent else False,
                    full_approved=(home_consent.full_access and not home_consent.automatic
                                   if home_consent else True),
                ),
            )
            return None

        prior = await self.store.run_write(reserve)
        if prior:
            return await self._view(prior, replayed=True)

        def claim(c: sqlite3.Connection) -> bool:
            return bool(
                c.execute(
                    """UPDATE dispatch_attempts SET status='claimed',updated_at=?
                WHERE action_id=? AND status='pending_claim' AND claim_state='active' AND receipt_check='verified'""",
                    (utc_now().isoformat(), action),
                ).rowcount
            )

        if not await self.store.run_write(claim):
            return await self._view(action)
        if start_state and self.source_reader:
            meta = self.source_reader.read_saved_source_metadata(origin.session_key)
            if (not meta or meta.state != start_state or not origin.same_origin(meta.state)
                    or (meta.recovery_required and (
                        meta.has_execution_lease or not self.settle_interrupted
                        or not await self.settle_interrupted(start_state)
                    ))):
                await self.store.run_write(lambda c: _source_hold(c, action, "unknown_effects"))
                raise DispatchError("origin_mismatch")
        args: dict[str, Any] = dict(
            action_id=action,
            receipt_id=receipt_id,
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
                await asyncio.to_thread(
                    self.queue.enqueue_next_turn,
                    **args,
                    predecessor_turn_id=req.predecessor_turn_id,
                )
            elif req.mode == "start":
                await self.queue.submit_start(
                    **args, pre_release_gate=self.pre_release_gate
                )
            else:
                assert req.target_run_id and req.target_turn_id
                await self.queue.submit_steer(
                    **args,
                    target_run_id=req.target_run_id,
                    target_turn_id=req.target_turn_id,
                    pre_release_gate=self.pre_release_gate,
                )
        except (OSError, ValueError):
            pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if isinstance(exc, CapacityExceededError):
                await self.store.run_write(lambda c: c.execute(
                    """UPDATE dispatch_attempts SET status='rejected',hold_reason='capacity_exceeded',
                    claim_state='released',updated_at=? WHERE action_id=? AND authorization_possible=0
                    AND status='claimed' AND claim_state='active'""", (utc_now().isoformat(), action),
                ).rowcount)
                raise DispatchError("capacity_exceeded") from exc
            raise
        # Returned acknowledgements can already be stale. Only the durable snapshot is truth.
        result = await self._view(action)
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
                WHERE action_id=? AND claim_state='active' AND status='claimed'""",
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

        records, readable = await asyncio.to_thread(self._ledger_snapshot)

        def snapshot(c: sqlite3.Connection) -> tuple[DispatchRequest, set[str], str]:
            row = c.execute(DISPATCH_SELECT + " WHERE action_id=?", (action,)).fetchone()
            if not row:
                raise DispatchError("origin_mismatch")
            current, mismatch = verified_record(row, records)
            if (not readable or mismatch or current is None or not _matches(row, record)
                    or row["receipt_id"] != record.receipt_id
                    or row["receipt_check"] != "verified"
                    or current.status not in ("queued", "unconfirmed")
                    or (current.status == "unconfirmed" and current.hold_reason != "gate_pending")
                    or current.status != record.status or current.hold_reason != record.hold_reason):
                raise DispatchError("payload_conflict")
            req = _request(row)
            # Validate the supplied gate copy as well as the durable destination.
            supplied, bad = verified_record(row, [record])
            if bad or supplied is None:
                raise DispatchError("payload_conflict")
            scope = json.loads(row["result_json"]).get("overlap_scope") or ""
            return req, _siblings(c, req.assignment_id), scope

        try:
            req, siblings, scope = await self.store.run_read(snapshot)
        except DispatchError as exc:
            if exc.code == "payload_conflict":
                return PreReleaseDecision(False, "unconfirmed", "Delivery unconfirmed")
            return PreReleaseDecision(False, "rejected", str(exc))
        blocked = None
        try:
            self._check_steer_binding(req)
            await self._overlap(req, siblings, confirmed_scope=scope)
        except DispatchError as exc:
            blocked = str(exc)

        # Session files must be read before acquiring the work database write lock.
        full = self.approval is not None and not await asyncio.to_thread(
            self.approval.sandbox, req.expected_origin,
        )
        enabled = self.approval is not None and self.approval.enabled()

        def authorize(c: sqlite3.Connection) -> PreReleaseDecision:
            row = _attempt(c, action)
            if _matches(row, record) and row["status"] in ("withdrawn", "rejected"):
                return PreReleaseDecision(False, "rejected", row["hold_reason"] or "Withdrawn")
            if _matches(row, record) and row["status"] == "held":
                return PreReleaseDecision(
                    False, "held", row["hold_reason"], bool(row["review_flagged"])
                )
            if not _matches(row, record) or row["claim_state"] != "active" or row["receipt_check"] != "verified":
                return PreReleaseDecision(
                    False, "unconfirmed", row["hold_reason"], bool(row["review_flagged"])
                )
            if row["status"] != "claimed" or row["authorization_possible"]:
                # Refused here, so the destination never wakes it: hold, never retry.
                reason = "Held · delivery state changed"
                _source_hold(c, action, reason)
                return PreReleaseDecision(False, "held", reason, bool(row["review_flagged"]))
            try:
                fresh, active, _ = snapshot(c)
                _check(c, fresh)
                self._validate(fresh)
                facts = json.loads(c.execute(
                    DISPATCH_SELECT + " WHERE d.action_id=?", (action,),
                ).fetchone()["result_json"])
                if (full and not facts.get("full_approved")) or (facts.get("automatic") and not enabled):
                    reason = "Held · owner approval needed"
                    _source_hold(c, action, reason)
                    _renew_consent(c, fresh, action, full)
                    return PreReleaseDecision(False, "held", reason)
                if blocked:
                    raise DispatchError("stale_required_input", blocked)
                if siblings != active:
                    raise DispatchError("checkout_overlap_refused", "Held · checkout overlap")
            except DispatchError as exc:
                _source_hold(c, action, str(exc))
                return PreReleaseDecision(False, "held", str(exc))
            c.execute(
                """UPDATE dispatch_attempts SET authorization_possible=1,updated_at=?
                WHERE action_id=? AND authorization_possible=0 AND status='claimed'
                AND claim_state='active' AND receipt_check='verified'""",
                (utc_now().isoformat(), action),
            )
            return PreReleaseDecision(True, "authorized")

        return await self.store.run_write(authorize)

    def _ledger_snapshot(self) -> tuple[list[RoutedInputRecord], bool]:
        try:
            return list(self.queue.snapshot_records()), True
        except (OSError, ValueError):
            return [], False

    async def _resolve(
        self, rows: list[sqlite3.Row], *, replayed: bool = False,
    ) -> list[DispatchStatusPayload]:
        records, readable = await asyncio.to_thread(self._ledger_snapshot)
        joined = [(row, *verified_record(row, records)) for row in rows]
        if readable:
            # No session lock is acquired from this SQLite transaction.
            def release(c: sqlite3.Connection) -> None:
                for row, record, mismatch in joined:
                    if mismatch and row["claim_state"] == "active" and row["receipt_check"] != "quarantined":
                        c.execute("""UPDATE dispatch_attempts SET receipt_check='quarantined',updated_at=?
                            WHERE action_id=? AND updated_at=? AND claim_state='active'""",
                            (utc_now().isoformat(), row["action_id"], row["updated_at"]))
                    elif not mismatch:
                        release_verified_claim(c, row, record)
            if any(row["claim_state"] == "active" and (
                (bad and row["receipt_check"] != "quarantined") or (r and r.status in ("withdrawn", "rejected"))
            )
                   for row, r, bad in joined):
                await self.store.run_write(release)
        return [_payload(row, record, readable=readable, mismatch=bad, replayed=replayed)
                for row, record, bad in joined]

    async def _view(self, action: str, *, replayed: bool = False) -> DispatchStatusPayload:
        rows = await self.store.run_read(lambda c: c.execute(
            DISPATCH_SELECT + " WHERE d.action_id=?", (action,),
        ).fetchall())
        if not rows:
            raise DispatchError("origin_mismatch")
        return (await self._resolve(rows, replayed=replayed))[0]

    async def hold_abandoned_reservations(self) -> None:
        # Kept as a startup entry point; verify unexpected receipts before changing permission.
        await self.reconcile_all_pending()

    @_translate_store_errors
    async def reconcile_all_pending(
        self, *, interrupt_delivery: bool = False,
    ) -> list[DispatchStatusPayload]:
        """Startup only, under the gateway's existing runtime ownership. Never submit or wake."""
        rows = await self.store.run_read(lambda c: c.execute(DISPATCH_SELECT).fetchall())
        def startup_snapshot() -> tuple[list[RoutedInputRecord], bool]:
            if not interrupt_delivery or not isinstance(self.queue, DestinationRoutedQueue):
                return self._ledger_snapshot()

            def verify_bindings(records: Sequence[RoutedInputRecord]) -> set[str]:
                return {
                    str(record.receipt_id) for row in rows
                    for record, mismatch in [verified_record(row, records, legacy=True)]
                    if record and not mismatch and row["receipt_check"] != "quarantined"
                    and row["status"] != "pending_claim"
                }

            try:
                return list(self.queue.interrupt_verified(verify_bindings)), True
            except (OSError, ValueError):
                return [], False

        records, readable = await asyncio.to_thread(startup_snapshot)

        def verify(c: sqlite3.Connection) -> None:
            now = utc_now().isoformat()
            for row in rows:
                record, mismatch = verified_record(row, records, legacy=True)
                pending = row["receipt_check"] == "pending"
                released = row["claim_state"] == "released"
                if not readable:
                    # Unreadable storage is not absence. Leave the checkpoint pending.
                    continue
                if released and (mismatch or (record and record.status == "consumed")):
                    logger.warning("Historical released dispatch requires owner review: {}", row["action_id"])
                    c.execute(
                        """UPDATE dispatch_attempts SET review_flagged=1 WHERE action_id=?""",
                        (row["action_id"],),
                    )
                if row["receipt_check"] == "quarantined":
                    # Version 12 lost two request fields. Only restore a fully matched,
                    # already consumed delivery. Never reauthorize an outstanding send.
                    if (row["v11_request_fields"] is not None and not released
                            and record is not None and not mismatch and record.status == "consumed"):
                        c.execute("""UPDATE dispatch_attempts SET receipt_check='verified',updated_at=?
                            WHERE action_id=? AND receipt_check='quarantined' AND claim_state='active'
                              AND updated_at=? AND receipt_id=? AND payload_digest=?""",
                            (now, row["action_id"], row["updated_at"], record.receipt_id,
                             record.payload_digest))
                    continue
                unresolved_absence = (
                    record is None and row["claim_state"] == "active"
                    and row["status"] in ("pending_claim", "claimed", "held")
                    and row["hold_reason"] != "Held · interrupted before claim"
                )
                if pending or unresolved_absence or mismatch:
                    status, reason = row["status"], row["hold_reason"]
                    check, claim, pinned = "verified", row["claim_state"], row["receipt_id"]
                    if mismatch or (status == "pending_claim" and record is not None):
                        check = "quarantined"
                    elif record:
                        pinned = record.receipt_id
                        # Retain only genuine pre-send source permission refusals.
                        if not (status == "held" and record.status in ("queued", "held")
                                and not row["authorization_possible"]):
                            status, reason = "claimed", None
                    elif status == "pending_claim":
                        status, reason = "held", "Held · interrupted before claim"
                    elif released and status in ("withdrawn", "rejected"):
                        pass
                    elif (status == "claimed" and not row["destination_receipt_json"]
                          and (pending or not row["authorization_possible"])):
                        status, reason, claim = "rejected", "Not admitted · interrupted before delivery", "released"
                    elif (status == "held" and not row["destination_receipt_json"]
                          and reason == "Held · interrupted before claim"):
                        pass
                    else:
                        check = "quarantined"
                    # Legacy delivery values must be normalised before the status guard fires.
                    if status not in ("pending_claim", "claimed", "held", "withdrawn", "rejected"):
                        status, reason = "claimed", None
                    c.execute(
                        """UPDATE dispatch_attempts SET status=?,hold_reason=?,claim_state=?,receipt_id=?,
                        receipt_check=?,destination_receipt_json=CASE WHEN ?='verified' THEN NULL
                        ELSE destination_receipt_json END,updated_at=? WHERE action_id=? AND updated_at=?""",
                        (status, reason, claim, pinned, check, check, now, row["action_id"], row["updated_at"]),
                    )
                current = c.execute(DISPATCH_SELECT + " WHERE d.action_id=?", (row["action_id"],)).fetchone()
                if record and not mismatch:
                    release_verified_claim(c, current, record)

        await self.store.run_write(verify)
        # Use the same coherent ledger snapshot for the returned startup views.
        current = await self.store.run_read(lambda c: c.execute(DISPATCH_SELECT).fetchall())
        return [_payload(row, record, readable=readable, mismatch=bad)
                for row in current for record, bad in [verified_record(row, records)]]

    @_translate_store_errors
    async def withdraw_dispatch(
        self, *, operation_id: str, project_id: str | None, action_id: str,
        actor_id: str = "owner", acknowledge_uncertain: bool = False,
    ) -> DispatchStatusPayload:
        if project_id is None:
            project_id = await self.store.run_read(lambda c: _attempt(c, action_id)["project_id"])
        parts = [project_id, action_id, actor_id]
        if acknowledge_uncertain:
            parts.append("acknowledge_uncertain")
        digest = canonical_payload_digest(parts)

        def intent(c: sqlite3.Connection) -> tuple[bool, bool, bool]:
            row = _attempt(c, action_id)
            if row["project_id"] != project_id or row["actor_id"] != actor_id:
                raise DispatchError("origin_mismatch")
            prior = get_receipt_by_operation_id_in_tx(c, operation_id)
            if prior:
                if prior.operation_kind != "projects.dispatch.withdraw" or prior.payload_digest != digest:
                    raise DispatchError("payload_conflict")
                return True, bool(prior.result["before"]), bool(prior.result.get("completed"))
            quarantined = row["receipt_check"] == "quarantined" or mismatch
            if quarantined and row["claim_state"] == "active" and not acknowledge_uncertain:
                raise DispatchError("receipt_mismatch")
            before = row["status"] == "pending_claim"
            source_exit = before or (quarantined and acknowledge_uncertain) or (
                row["status"] == "held" and row["hold_reason"] == "Held · interrupted before claim"
                and row["receipt_check"] == "verified" and record is None and readable
            )
            if source_exit:
                c.execute("""UPDATE dispatch_attempts SET status='withdrawn',hold_reason=?,
                    claim_state='released',receipt_check=CASE WHEN ? THEN 'quarantined' ELSE receipt_check END,
                    updated_at=? WHERE action_id=?""",
                    (MARKED_NOT_SENT if acknowledge_uncertain else None, quarantined,
                     utc_now().isoformat(), action_id))
            record_receipt_in_tx(
                c, operation_id=operation_id, operation_kind="projects.dispatch.withdraw",
                project_id=project_id, actor_kind="owner", actor_id=actor_id, payload_digest=digest,
                result=dict(before=before, action_id=action_id, acknowledge_uncertain=acknowledge_uncertain,
                            completed=source_exit, source_exit=source_exit),
            )
            return False, before, source_exit

        # Files lock comes first. No await or SQLite->files inversion inside this worker.
        def exit_sync() -> tuple[bool, bool]:
            def perform() -> tuple[bool, bool]:
                nonlocal record, readable, mismatch
                records, readable = self._ledger_snapshot()
                row = self.store.run_read_sync(lambda c: c.execute(
                    DISPATCH_SELECT + " WHERE d.action_id=?", (action_id,),
                ).fetchone())
                if row is None:
                    raise DispatchError("origin_mismatch")
                record, mismatch = verified_record(row, records)
                replayed, before, completed = self.store.run_write_sync(intent)
                if not completed:
                    if readable and record and not mismatch and row["receipt_check"] == "verified":
                        self.queue.withdraw_action(row["source_session_key"], action_id,
                                                   acknowledge_uncertain=acknowledge_uncertain)
                    elif not readable or mismatch or row["receipt_check"] == "pending":
                        return replayed, before
                    # Persist completion of a no-op too; replay may not later cancel new uncertainty.
                    self.store.run_write_sync(lambda c: c.execute(
                        "UPDATE operation_receipts SET result_json=json_set(result_json,'$.completed',json('true')) WHERE operation_id=?",
                        (operation_id,),
                    ).rowcount)
                return replayed, before
            if isinstance(self.queue, DestinationRoutedQueue):
                with self.queue.backend.locked_session_files():
                    return perform()
            return perform()

        record: RoutedInputRecord | None = None
        readable = False
        mismatch = False
        worker = asyncio.create_task(asyncio.to_thread(exit_sync))
        try:
            replayed, before = await asyncio.shield(worker)
        except asyncio.CancelledError:
            # Drain the durable owner exit before allowing cancellation to escape.
            await worker
            raise
        result = await self._view(action_id)
        return dict(operation_id=operation_id, replayed=replayed, action_id=action_id,
                    status=result["status"], withdrawn_before_claim=before,
                    reconciliation_requested=not before, delivery_label=result["delivery_label"])

    @_translate_store_errors
    async def finished_send_actions(
        self, *, assignment_id: str | None = None, project_id: str | None = None,
    ) -> set[str]:
        """Sends to one chat, or in one Project, that the destination ledger records as consumed.

        Such a send keeps its claim so the step is never sent twice. Anything unreadable,
        unverified or mismatched is left out, so callers treat it as still on the way.
        """
        rows = await self.store.run_read(lambda c: c.execute(
            DISPATCH_SELECT + " WHERE (d.assignment_id=? OR d.project_id=?) AND d.claim_state='active'",
            (assignment_id, project_id),
        ).fetchall())
        if not rows:
            return set()
        records, readable = await asyncio.to_thread(self._ledger_snapshot)
        finished: set[str] = set()
        for row in rows:
            record, mismatch = verified_record(row, records)
            if (readable and not mismatch and record is not None and record.status == "consumed"
                    and row["receipt_check"] == "verified"):
                finished.add(str(row["action_id"]))
        return finished

    @_translate_store_errors
    async def list_active_dispatches(self, project_id: str | None) -> list[DispatchStatusPayload]:
        rows = await self.store.run_read(lambda c: c.execute(
            DISPATCH_SELECT + " WHERE d.project_id IS ? AND d.claim_state='active' ORDER BY d.created_at",
            (project_id,),
        ).fetchall())
        if not rows:
            return []
        return [item for item in await self._resolve(rows) if item["status"] not in ("withdrawn", "rejected")]
