"""Owner-confirmed idle launches. No execution or delivery capability lives here."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

from kohaku.config.schema import Config
from kohaku.projects.dispatcher import DISPATCH_SELECT, release_verified_claim, verified_record
from kohaku.projects.model_routing import ResolvedModelChoice, recheck_model_choice
from kohaku.projects.models import SourceOrigin, utc_now
from kohaku.projects.receipts import OperationPayloadConflictError, canonical_payload_digest
from kohaku.projects.store import ActiveAssignmentConflictError, RevisionConflictError, WorkStore
from kohaku.security.workspace_access import WorkspaceScope
from kohaku.security.workspace_policy import is_path_within
from kohaku.session.allocation import SandboxChat, SessionAllocator
from kohaku.session.execution_owner import ExecutionBusyError, execution_lock_guard
from kohaku.session.next_turn_preferences import read_preferences
from kohaku.session.routed_queue import DestinationRoutedQueue
from kohaku.session.session_handles import SESSION_HANDLE_METADATA_KEY
from kohaku.session.source import validate_execution_links
from kohaku.session.source_store import SourceSnapshot

Text = Annotated[str, StringConstraints(min_length=1, max_length=512, pattern=r"^\S(.*\S)?$")]
Revision = Annotated[int, Field(gt=0)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class LaunchOwner(_Frozen):
    principal: Text
    installation: Text


class Predecessor(_Frozen):
    assignment_id: Text
    revision: Revision
    origin: SourceOrigin


class LaunchInput(_Frozen):
    """A permitted immutable work reference, never a path or a grant."""

    entry_id: Text
    revision: Revision


class LaunchRequest(_Frozen):
    request_id: Text
    project_id: Text
    outcome_id: Text | None = None
    role: Text
    # Empty when the owner did not name the session. Its first turn names it.
    title: Annotated[str, StringConstraints(max_length=512, pattern=r"^(\S(.*\S)?)?$")]
    choice: ResolvedModelChoice
    workspace: str = Field(min_length=1, max_length=4096)
    worktree_branch: Text | None = None
    inputs: tuple[LaunchInput, ...] = Field(default=(), max_length=64)
    predecessor: Predecessor | None = None


@dataclass(frozen=True)
class LaunchReceipt:
    identity: str
    state: Literal["reserved", "unknown", "allocated", "linked", "abandoned"]
    origin: SourceOrigin | None
    successor_id: str | None


class LaunchHeldError(RuntimeError):
    """The owner must reconcile the reservation before completing the handoff."""


def _receipt(row: sqlite3.Row) -> LaunchReceipt:
    origin = row["origin_json"]
    state = row["state"]
    if state not in ("reserved", "unknown", "allocated", "linked", "abandoned"):
        raise LaunchHeldError("invalid launch state")
    return LaunchReceipt(
        str(row["identity"]), state,
        SourceOrigin.model_validate_json(origin) if origin else None, row["successor_id"],
    )


def _check_work(c: sqlite3.Connection, req: LaunchRequest, default_workspace: Path) -> None:
    project, outcome, old = req.project_id, req.outcome_id, req.predecessor
    row = c.execute(
        "SELECT workspace_refs_json FROM projects WHERE id=? AND NOT archived", (project,),
    ).fetchone()
    if not row:
        raise LaunchHeldError("project unavailable")
    roots = TypeAdapter(list[str]).validate_json(row[0])
    if req.worktree_branch:
        # A sibling checkout is only eligible via the owner's verified Git receipt.
        if not c.execute(
            """SELECT 1 FROM creation_previews p JOIN projects j ON j.id=p.project_id
               WHERE p.project_id=? AND p.kind='worktree' AND p.state='ready'
               AND p.project_revision=j.revision AND json_extract(preview,'$.tree.destination')=?
               AND json_extract(preview,'$.tree.branch')=?""",
            (project, req.workspace, req.worktree_branch),
        ).fetchone():
            raise LaunchHeldError("unverified project checkout")
    elif roots:
        if not any(is_path_within(req.workspace, root) for root in roots):
            raise LaunchHeldError("workspace outside project folders")
    elif Path(req.workspace) != default_workspace:
        raise LaunchHeldError("folderless project requires default workspace")
    if outcome and not c.execute(
        """SELECT 1 FROM outcomes WHERE project_id=? AND id=?
           AND disposition='open' AND NOT held""", (project, outcome),
    ).fetchone():
        raise LaunchHeldError("outcome unavailable")
    if old and not c.execute(
        """SELECT 1 FROM assignments WHERE project_id=? AND outcome_id IS ?
           AND id=? AND active AND revision=? AND store_identity=? AND session_key=?
           AND incarnation=? AND generation=?""",
        (project, outcome, old.assignment_id, old.revision, old.origin.store_identity,
         old.origin.session_key, old.origin.incarnation, old.origin.generation),
    ).fetchone():
        raise RevisionConflictError("predecessor changed")
    if c.execute(
        """SELECT 1 FROM assignments WHERE project_id=? AND outcome_id IS ?
           AND role=? AND active AND id IS NOT ?""",
        (project, outcome, req.role, old.assignment_id if old else None),
    ).fetchone():
        raise ActiveAssignmentConflictError("role already assigned")
    for ref in req.inputs:
        if not c.execute(
            """SELECT 1 FROM work_entries e WHERE project_id=? AND id=? AND revision=?
               AND NOT is_fixture AND kind IN ('note','result','decision')
               AND (kind!='decision' OR NOT EXISTS (
                   SELECT 1 FROM work_entries d WHERE d.project_id=e.project_id
                   AND d.kind='decision' AND d.subject=e.subject AND d.revision>e.revision))""",
            (project, ref.entry_id, ref.revision),
        ).fetchone():
            raise LaunchHeldError("input no longer current")


class SessionLifecycle:
    """Host callbacks are synchronous, fail-closed snapshots, never network calls.

    visible checks the authenticated principal and receipt audience. authorize
    verifies the exact confirmation, workspace and each input for this recipient.
    settled covers runtime admissions, direct input, helpers and child processes
    outside the durable execution lock. None of these checks issues grants.
    """

    def __init__(
        self, store: WorkStore, allocator: SessionAllocator, *,
        config: Callable[[], Config],
        visible: Callable[[LaunchOwner, LaunchRequest, SourceOrigin | None], bool],
        authorize: Callable[[LaunchOwner, LaunchRequest, SourceOrigin | None], WorkspaceScope],
        settled: Callable[[SourceOrigin], bool],
    ):
        self.store = store
        self.allocator = allocator
        self.config = config
        self.visible = visible
        self.authorize = authorize
        self.settled = settled
        self.queue = DestinationRoutedQueue(allocator.sessions.routed_backend)

    def _identity(self, owner: LaunchOwner, request_id: str) -> str:
        return canonical_payload_digest(
            [self.store.owner_store_id, owner.principal, owner.installation, "launch", request_id]
        )

    def _visible(self, owner: LaunchOwner, req: LaunchRequest, origin: SourceOrigin | None) -> None:
        if self.visible(owner, req, origin) is not True:
            raise PermissionError("launch unavailable")

    async def lookup(
        self, owner: LaunchOwner, request_id: str,
    ) -> tuple[LaunchRequest, LaunchReceipt] | None:
        """Read the confirmed request after restart without resubmitting anything."""
        identity = self._identity(owner, request_id)
        row = await self.store.run_read(lambda c: c.execute(
            "SELECT * FROM launch_reservations WHERE identity=?", (identity,),
        ).fetchone())
        if row is None:
            return None
        req = LaunchRequest.model_validate_json(row["confirmed_json"])
        receipt = _receipt(row)
        self._visible(owner, req, receipt.origin)
        if (request_id != req.request_id
                or canonical_payload_digest(req.model_dump(mode="json")) != row["payload_digest"]):
            raise LaunchHeldError("invalid reservation")
        return req, receipt

    async def pending(self, owner: LaunchOwner) -> list[tuple[LaunchRequest, LaunchReceipt]]:
        """Discover visible incomplete confirmations without allocating or linking."""
        ids = await self.store.run_read(lambda c: [
            str(row[0]) for row in c.execute(
                """SELECT request_id FROM launch_reservations
                   WHERE principal=? AND installation=? AND state NOT IN ('linked','abandoned')
                   ORDER BY created_at,identity""", (owner.principal, owner.installation),
            )
        ])
        result: list[tuple[LaunchRequest, LaunchReceipt]] = []
        for request_id in ids:
            try:
                item = await self.lookup(owner, request_id)
            except PermissionError:
                continue
            if item and item[1].state not in ("linked", "abandoned"):
                result.append(item)
        return result

    async def abandon(self, owner: LaunchOwner, request_id: str) -> LaunchReceipt:
        """Owner exit: identity/digest CAS, independent of current project or grants."""
        prior = await self.lookup(owner, request_id)
        if prior is None:
            raise LaunchHeldError("launch unavailable")
        req, receipt = prior
        digest = canonical_payload_digest(req.model_dump(mode="json"))

        def write(c: sqlite3.Connection) -> LaunchReceipt:
            row = c.execute(
                "SELECT * FROM launch_reservations WHERE identity=? AND payload_digest=?",
                (receipt.identity, digest),
            ).fetchone()
            if row is None:
                raise LaunchHeldError("reservation changed")
            current = _receipt(row)
            if current.state == "abandoned":
                return current
            if current != receipt or current.state not in ("reserved", "unknown"):
                raise LaunchHeldError("launch cannot be abandoned")
            c.execute(
                """UPDATE launch_reservations SET state='abandoned',updated_at=?
                   WHERE identity=? AND payload_digest=? AND state=?""",
                (utc_now().isoformat(), receipt.identity, digest, current.state),
            )
            return LaunchReceipt(receipt.identity, "abandoned", None, None)

        return await self.store.run_write(write)

    async def sweep_unknown(self, request_id: str | None = None) -> None:
        """Startup is lookup-only. Each failed probe leaves its reservation intact."""
        rows = await self.store.run_read(lambda c: c.execute(
            """SELECT * FROM launch_reservations WHERE state='unknown'
               AND (? IS NULL OR request_id=?)""", (request_id, request_id),
        ).fetchall())
        for row in rows:
            try:
                owner = LaunchOwner(principal=row["principal"], installation=row["installation"])
                req = LaunchRequest.model_validate_json(row["confirmed_json"])
                prior = await self.lookup(owner, req.request_id)
                if prior is None or prior[1].state != "unknown":
                    continue
                # The allocator raises for both absent and unverifiable sources.
                # Establish definite absence with a canonical read first; existing
                # sources still require the allocator's intent/incarnation check.
                found = await asyncio.to_thread(
                    self.allocator.sessions.read_existing_canonical_source,
                    "websocket:" + prior[1].identity, header_only=True,
                )
                if found is None:
                    await self.abandon(owner, req.request_id)
                else:
                    await asyncio.to_thread(self._run, owner, req, prior[1])
            except Exception:
                logger.warning("Launch startup lookup requires owner review")

    def _chat(
        self, owner: LaunchOwner, req: LaunchRequest, origin: SourceOrigin | None,
    ) -> SandboxChat:
        self._visible(owner, req, origin)
        scope = self.authorize(owner, req, origin)
        root = scope.project_path
        if (str(root) != req.workspace or not root.is_dir() or root.resolve(strict=True) != root
                or scope.access_mode != "restricted" or not scope.restrict_to_workspace
                or scope.selection_source != "user"):
            raise LaunchHeldError("workspace changed or not authorized for Sandbox")
        choice = req.choice
        checked = recheck_model_choice(self.config(), choice)
        if (choice.scope != "session_default" or not choice.matches_requested_locality
                or not checked.ok or checked.current != choice):
            raise LaunchHeldError("model choice requires review")
        return SandboxChat(
            self._identity(owner, req.request_id), canonical_payload_digest(req.model_dump(mode="json")),
            req.title, choice.preset, choice.reasoning_effort, scope,
        )

    async def reserve(
        self, owner: LaunchOwner, req: LaunchRequest, *,
        claim_preview: Callable[[sqlite3.Connection], None] | None = None,
    ) -> LaunchReceipt:
        prior = await self.lookup(owner, req.request_id)
        if prior:
            if prior[0] != req:
                raise OperationPayloadConflictError("launch payload changed")
            return prior[1]
        chat = self._chat(owner, req, None)
        old = req.predecessor

        def write(c: sqlite3.Connection) -> LaunchReceipt:
            row = c.execute(
                "SELECT * FROM launch_reservations WHERE identity=?", (chat.identity,),
            ).fetchone()
            if row:
                if row["payload_digest"] != chat.digest:
                    raise OperationPayloadConflictError("launch payload changed")
                return _receipt(row)
            _check_work(c, req, self.allocator.sessions.workspace)
            if claim_preview:
                claim_preview(c)
            now = utc_now().isoformat()
            try:
                c.execute(
                    """INSERT INTO launch_reservations
                    (identity,principal,installation,request_id,payload_digest,confirmed_json,
                     project_id,outcome_id,role,predecessor_id,predecessor_revision,state,
                     created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,'reserved',?,?)""",
                    (chat.identity, owner.principal, owner.installation, req.request_id,
                     chat.digest, req.model_dump_json(), req.project_id, req.outcome_id, req.role,
                     old.assignment_id if old else None, old.revision if old else None, now, now),
                )
            except sqlite3.IntegrityError as exc:
                raise ActiveAssignmentConflictError("competing launch") from exc
            if old:
                c.execute(
                    """UPDATE dispatch_attempts SET status='held',
                       hold_reason='replacement_pending',updated_at=? WHERE assignment_id=?
                       AND claim_state='active' AND authorization_possible=0
                       AND status IN ('pending_claim','claimed')""",
                    (now, old.assignment_id),
                )
            return LaunchReceipt(chat.identity, "reserved", None, None)

        receipt = await self.store.run_write(write)
        self._visible(owner, req, receipt.origin)
        return receipt

    def _idle(self, origin: SourceOrigin, *, predecessor: bool) -> SourceSnapshot | None:
        sessions = self.allocator.sessions
        if self.settled(origin) is not True:
            raise LaunchHeldError("writer or admission unresolved")
        if predecessor and sessions.has_managed_authority:
            mode = sessions.resolve_session_mode(origin.session_key)
            if (mode.state == "deleted" and mode.incarnation == origin.incarnation
                    and mode.generation == origin.generation
                    and not self.queue.backend.source.store_identity_differs(origin.store_identity)):
                # A verified tombstone proves retirement, but no final source revision.
                return None
        source = sessions.read_existing_canonical_source(origin.session_key)
        if not source or SourceOrigin.from_origin(source[1].state) != origin:
            raise LaunchHeldError("source changed")
        metadata = source[1].header["metadata"]
        if (validate_execution_links(source[1].events)
                or "execution_lease" in metadata or "execution_recovery_required" in metadata
                or any(metadata.get(name) for name in (
                    "source_pending_followups", "pending_user_turn", "pending_user_followups",
                    "busy_inbox", "runtime_checkpoint",
                ))):
            raise LaunchHeldError("writer or admission unresolved")
        return source[1]

    def _check_queue(self, origin: SourceOrigin, old: Predecessor | None) -> set[str]:
        # Caller already holds session-files. Read/withdraw BEFORE opening a SQL write.
        records = self.queue.snapshot_records()
        attempts = self.store.run_read_sync(lambda c: c.execute(
            DISPATCH_SELECT + " WHERE d.source_session_key=? AND d.claim_state='active'",
            (origin.session_key,),
        ).fetchall())
        consumed: set[str] = set()
        by_action = {row["action_id"]: row for row in attempts}
        for row in attempts:
            record, mismatch = verified_record(row, records)
            if mismatch or row["receipt_check"] != "verified":
                raise LaunchHeldError("dispatch binding unresolved")
            if record is None and (row["status"] != "held" or row["authorization_possible"]):
                raise LaunchHeldError("dispatch admission unresolved")
            if record and record.status == "consumed":
                consumed.add(str(row["action_id"]))
            elif record and record.status in ("withdrawn", "rejected"):
                terminal_attempt, terminal_record = row, record
                self.store.run_write_sync(lambda c: release_verified_claim(c, terminal_attempt, terminal_record))
        for record in records:
            if record.session_key != origin.session_key or record.status in ("consumed", "withdrawn", "rejected"):
                continue
            row = by_action.get(record.action_id)
            if (row is None or not old or row["assignment_id"] != old.assignment_id
                    or row["status"] != "held" or row["hold_reason"] != "replacement_pending"
                    or record.status not in ("queued", "held")):
                raise LaunchHeldError("destination admission unresolved")
            # Full binding was verified above. Source permission is fenced before ledger withdrawal.
            withdrawn = self.queue.withdraw_action(origin.session_key, record.action_id)
            attempt = row
            self.store.run_write_sync(lambda c: release_verified_claim(c, attempt, withdrawn))

        return consumed

    def _advance(
        self, owner: LaunchOwner, req: LaunchRequest, chat: SandboxChat,
        receipt: LaunchReceipt, stack: ExitStack,
    ) -> LaunchReceipt:
        # Hold the session guards through the WorkStore commit, never across an await.
        old = req.predecessor
        backend = self.queue.backend
        if old:
            stack.enter_context(execution_lock_guard(backend, old.origin.session_key))
        if receipt.origin:
            stack.enter_context(execution_lock_guard(backend, chat.key))
        stack.enter_context(backend.locked_session_files())
        previous = self._idle(old.origin, predecessor=True) if old else None
        ended = previous.state.revision if previous else None
        new = None
        if receipt.origin:
            new = self._idle(receipt.origin, predecessor=False)
            if new is None:
                raise LaunchHeldError("missing allocated session")
            expected = chat.metadata()
            metadata = new.header["metadata"]
            # Fresh-only subset of WP-8. No retained events, summaries, previous
            # settings, pending effects or unknown portable metadata are eligible.
            if (new.events or new.checkpoint or new.state.session_key != chat.key
                    or any(metadata.get(k) != v for k, v in expected.items())
                    or set(metadata) - set(expected) - {"source_schema_version", SESSION_HANDLE_METADATA_KEY}
                    or read_preferences(backend, chat.key) is not None):
                raise LaunchHeldError("allocated session no longer fresh")

        consumed: set[str] = self._check_queue(old.origin, old) if old else set()
        if receipt.origin:
            self._check_queue(receipt.origin, None)

        def commit(c: sqlite3.Connection) -> LaunchReceipt:
            row = c.execute(
                "SELECT * FROM launch_reservations WHERE identity=?", (chat.identity,),
            ).fetchone()
            if not row or row["payload_digest"] != chat.digest:
                raise LaunchHeldError("reservation changed")
            current = _receipt(row)
            if current != receipt:
                if current.state == "linked":
                    return current
                raise LaunchHeldError("launch in progress")
            _check_work(c, req, self.allocator.sessions.workspace)
            # launch_hold_new_delivery fences new source attempts while files remain locked.
            if old:
                for attempt in c.execute(
                    "SELECT * FROM dispatch_attempts WHERE assignment_id=? AND claim_state='active'",
                    (old.assignment_id,),
                ):
                    if attempt["receipt_check"] != "verified" or (
                        attempt["action_id"] not in consumed and (
                            attempt["status"] != "held" or attempt["authorization_possible"]
                        )
                    ):
                        raise LaunchHeldError("dispatch admission unresolved")
            if self._chat(owner, req, receipt.origin) != chat:
                raise LaunchHeldError("authorization changed")
            now = utc_now().isoformat()
            if not new:
                c.execute(
                    "UPDATE launch_reservations SET state='unknown',updated_at=? WHERE identity=?",
                    (now, chat.identity),
                )
                return LaunchReceipt(chat.identity, "unknown", None, None)
            state = new.state
            if c.execute(
                "SELECT 1 FROM assignments WHERE store_identity=? AND session_key=?",
                (state.store_identity, state.session_key),
            ).fetchone():
                raise LaunchHeldError("session has prior assignments")
            if old:
                if c.execute(
                    """UPDATE assignments SET active=0, revision=revision+1,
                       ended_at=?,ended_source_revision=? WHERE id=? AND active AND revision=?""",
                    (now, ended, old.assignment_id, old.revision),
                ).rowcount != 1:
                    raise RevisionConflictError("predecessor changed")
            successor = "asg_" + uuid4().hex
            c.execute(
                """INSERT INTO assignments (id,project_id,outcome_id,role,store_identity,
                   session_key,incarnation,generation,started_source_revision,started_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (successor, req.project_id, req.outcome_id, req.role, state.store_identity,
                 state.session_key, state.incarnation, state.generation, state.revision, now),
            )
            c.execute(
                """UPDATE launch_reservations SET state='linked',successor_id=?,updated_at=?
                   WHERE identity=?""", (successor, now, chat.identity),
            )
            return LaunchReceipt(chat.identity, "linked", receipt.origin, successor)

        return self.store.run_write_sync(commit)

    def _run(
        self, owner: LaunchOwner, req: LaunchRequest, receipt: LaunchReceipt,
    ) -> LaunchReceipt:
        if receipt.state in ("reserved", "unknown"):
            digest = canonical_payload_digest(req.model_dump(mode="json"))
            chat = None
            if receipt.state == "reserved":
                chat = self._chat(owner, req, None)
                with ExitStack() as stack:
                    receipt = self._advance(owner, req, chat, receipt, stack)
                if receipt.state == "linked":
                    self._visible(owner, req, receipt.origin)
                    return receipt
            # Recover the identity even if the original permissions or model
            # have since changed. Recheck both before linking or disclosure.
            try:
                if chat is None:
                    source = self.allocator.lookup(receipt.identity, digest)
                else:
                    source = self.allocator.allocate(chat)
            except Exception as exc:
                raise LaunchHeldError("allocation unknown, reconcile by identity") from exc
            origin = SourceOrigin.from_origin(source.state)

            def record(c: sqlite3.Connection) -> LaunchReceipt:
                c.execute(
                    """UPDATE launch_reservations SET state='allocated',session_key=?,
                       origin_json=?,updated_at=? WHERE identity=? AND state='unknown'
                       AND payload_digest=?""",
                    (origin.session_key, origin.model_dump_json(), utc_now().isoformat(),
                     receipt.identity, digest),
                )
                row = c.execute(
                    "SELECT * FROM launch_reservations WHERE identity=?", (receipt.identity,),
                ).fetchone()
                if row and row["state"] == "abandoned":
                    # An allocation already in flight may publish after the exit.
                    # Its chat stays ordinary; no assignment may adopt it.
                    return _receipt(row)
                if not row or _receipt(row).origin != origin:
                    raise LaunchHeldError("allocated origin changed")
                return _receipt(row)

            receipt = self.store.run_write_sync(record)
        if receipt.state == "allocated":
            chat = self._chat(owner, req, receipt.origin)
            with ExitStack() as stack:
                receipt = self._advance(owner, req, chat, receipt, stack)
        self._visible(owner, req, receipt.origin)
        return receipt

    async def reconcile(self, owner: LaunchOwner, request_id: str) -> LaunchReceipt:
        """Resume a persisted confirmation. Unknown allocations are lookup-only."""
        prior = await self.lookup(owner, request_id)
        if not prior:
            raise LaunchHeldError("launch unavailable")
        return await self.launch(owner, prior[0])

    async def launch(self, owner: LaunchOwner, req: LaunchRequest) -> LaunchReceipt:
        receipt = await self.reserve(owner, req)
        if receipt.state in ("linked", "abandoned"):
            return receipt
        try:
            return await asyncio.to_thread(self._run, owner, req, receipt)
        except ExecutionBusyError as exc:
            raise LaunchHeldError("active session writer") from exc
