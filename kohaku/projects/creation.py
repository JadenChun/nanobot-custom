"""Owner-only preview, explicit confirmation and recovery for Projects."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator

from kohaku.projects.checkout_overlap import Writer, assess_checkout_overlap
from kohaku.projects.lifecycle import (
    LaunchHeldError,
    LaunchOwner,
    LaunchRequest,
    Predecessor,
    SessionLifecycle,
)
from kohaku.projects.model_routing import resolve_routing_choice
from kohaku.projects.models import ProjectRecord, SourceOrigin
from kohaku.projects.receipts import (
    OperationPayloadConflictError,
    OperationReceipt,
    canonical_payload_digest,
    find_replay_receipt_in_tx,
    record_receipt_in_tx,
)
from kohaku.projects.request_limits import origin_field_error
from kohaku.projects.worktree import (
    WorktreeInUseError,
    WorktreePreview,
    create_worktree,
    discard_worktree,
    preview_worktree,
    reconcile_worktree,
    remove_worktree,
    worktree_receipt_exists,
)
from kohaku.security.workspace_access import WorkspaceScope, validate_workspace_scope_payload
from kohaku.session.allocation import SessionAllocator
from kohaku.session.webui_turns import websocket_turn_reserved

if TYPE_CHECKING:
    from kohaku.agent.tools.context import RequestContext
    from kohaku.projects.assistant_tools import WorkProposalPayload
    from kohaku.projects.gateway_dispatch import GatewayDispatch
    from kohaku.projects.mutations import ProjectsMutationService


class _Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    operation_id: str = Field(min_length=1, max_length=128)
    project_id: str | None = Field(max_length=128)
    kind: Literal["session", "worktree"]
    workspace: str = Field(max_length=4096)
    branch: str | None = Field(None, max_length=64, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
    checkout_id: str | None = Field(default=None, max_length=128)
    role: str = Field(default="", max_length=512)
    title: str = Field(default="", max_length=512)
    preset: str = Field(default="default", max_length=128)
    effort: str | None = Field(default=None, max_length=128)
    proposal_id: str | None = Field(default=None, max_length=128)
    predecessor: Predecessor | None = None

    @field_validator("predecessor")
    @classmethod
    def _bound_predecessor(cls, predecessor: Predecessor | None) -> Predecessor | None:
        if predecessor is not None and (
            message := origin_field_error(
                predecessor.origin.model_dump(), label="predecessor.origin"
            )
        ):
            raise ValueError(message)
        return predecessor


class _Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    operation_id: str = Field(max_length=128)
    project_id: str | None = Field(max_length=128)
    preview_id: str = Field(max_length=128)
    digest: str = Field(max_length=128)


class _Preview(BaseModel):
    draft: _Draft
    revision: int
    directory: tuple[int, int]
    tree: WorktreePreview | None = None
    request: LaunchRequest | None = None

    @property
    def digest(self) -> str:
        return canonical_payload_digest(self.model_dump(mode="json"))


def _directory(path: Path) -> tuple[int, int]:
    if not path.is_absolute() or path.resolve(strict=True) != path or not path.is_dir():
        raise LaunchHeldError("Workspace changed")
    info = path.stat()
    return info.st_dev, info.st_ino


class ProjectCreation:
    def __init__(
        self, runtime: GatewayDispatch, *, home_key: Callable[[], str | None] | None = None
    ):
        self.home_key = home_key
        self.mutations: ProjectsMutationService | None = None
        self.delete_chat: Callable[[SourceOrigin, int], bool] | None = None
        self.runtime = runtime
        self.store = runtime.dispatcher.store
        self.sessions = runtime.agent.sessions
        self.owner = LaunchOwner(principal="owner", installation=self.store.owner_store_id)

    async def destination(self, ctx: RequestContext, handle: str, key: str) -> WorkProposalPayload:
        from kohaku.projects.assistant_tools import ProposalWorkspaceScope, WorkProposalPayload
        from kohaku.session.session_handles import SessionHandleResolver, normalize_session_handle
        from kohaku.webui.session_identity import webui_chat_id

        name = normalize_session_handle(handle)
        seen = ctx.listed_chats.get(name)
        from kohaku.webui.home_history import is_archived

        if not seen or seen.session_key == ctx.session_key or is_archived(seen.session_key) or not webui_chat_id(seen.session_key):
            raise ValueError("Use list_sessions in this turn and select another app chat by @handle.")
        current = await asyncio.to_thread(SessionHandleResolver(self.sessions).resolve, name)
        saved = self.sessions.read_saved_source_metadata(seen.session_key)
        origin = SourceOrigin.from_origin(seen)
        if (not current or current.session_key != seen.session_key or not saved or not saved.webui
                or not origin.same_origin(saved.state)):
            raise ValueError("The chat changed. Look it up again before sending.")
        assignment = await self.store.get_active_assignment_for_session(seen.store_identity, seen.session_key)
        if assignment is None:
            assignment = await self.store.link_session(
                origin=origin, project_id=None, role="@" + name, started_source_revision=saved.state.revision,
            )
        if not origin.same_origin(assignment.origin):
            raise ValueError("The linked chat changed. Refresh before sending.")
        project = await self.store.get_project(assignment.project_id) if assignment.project_id else None
        header = self.sessions.read_session_metadata(seen.session_key) or {}
        metadata: dict[str, Any] = header.get("metadata") or {}
        title = str(metadata.get("title") or "@" + name)
        return WorkProposalPayload(
            proposal_id=key, step_id=key, step_revision=1, mode="reuse_idle",
            project_id=assignment.project_id, project_name=project.name if project else None,
            destination_assignment_id=assignment.id, assignment_revision=assignment.revision,
            destination_session_key=seen.session_key, destination_label=title, role=assignment.role,
            expected_origin=origin, workspace_scope=ProposalWorkspaceScope(shared_context_summary=""),
            fit_rationale="Selected by @" + name,
        )

    def route(self, proposal: WorkProposalPayload) -> WorkProposalPayload:
        """Bind delivery to a specific live turn, or to the current idle revision."""
        origin = proposal.expected_origin
        if not origin:
            raise LaunchHeldError("Missing destination")
        saved = self.sessions.read_saved_source_metadata(origin.session_key)
        if not saved or not origin.same_origin(saved.state):
            raise LaunchHeldError("The chat changed. Look it up again.")
        run = self.runtime.agent.run_control.snapshot(origin.session_key)
        fields: dict[str, Any] = dict(start_revision=None, target_turn_id=None,
                                      target_run_id=None, predecessor_turn_id=None)
        if not run:
            if saved.has_execution_lease:
                raise LaunchHeldError("The chat is changing turns. Look it up again.")
            fields.update(mode="reuse_idle", start_revision=saved.state.revision)
        elif (run.get("source_incarnation") != origin.incarnation or not run.get("turn_id")
              or run.get("state") not in {"running", "waiting_approval"}):
            raise LaunchHeldError("Cannot verify the active turn.")
        elif proposal.timing == "now" and run.get("can_steer") and run.get("run_id"):
            fields.update(mode="steer_active", target_turn_id=run.get("turn_id"),
                          target_run_id=run.get("run_id"))
        else:
            fields.update(mode="queue_next_turn", predecessor_turn_id=run.get("turn_id"))
            if proposal.timing == "now":
                notice = "Cannot steer this turn. Queued delivery will follow the current work."
                fields.update(warnings=list(dict.fromkeys([*proposal.warnings, notice])))
        return proposal.model_copy(update=fields)

    async def offer_management(
        self, ctx: RequestContext, action: str, handle: str, *, project_id: str | None = None,
    ) -> str:
        if not ctx.source_state or action not in {"stop", "archive", "restore", "delete", "link"}:
            raise ValueError("Invalid chat action")
        key = "prop_" + uuid4().hex
        proposal = await self.destination(ctx, handle, key)
        origin = proposal.expected_origin
        assert origin
        saved = self.sessions.read_saved_source_metadata(origin.session_key)
        if not saved or not origin.same_origin(saved.state):
            raise ValueError("Chat changed. Look it up again.")
        fields: dict[str, Any] = dict(chat_action=action, start_revision=saved.state.revision)
        summary = f"{action.capitalize()} {proposal.destination_label}"
        if action == "link":
            project = await self.store.get_project(project_id) if project_id else None
            if not project or project.archived or proposal.project_id:
                raise ValueError("Choose an unlinked chat and an active Project.")
            fields.update(link_project_id=project.id)
            summary = f"Link {proposal.destination_label} to {project.name}"
        if action == "stop":
            run = self.runtime.agent.run_control.snapshot(origin.session_key)
            if not run or not run.get("can_stop") or run.get("source_incarnation") != origin.incarnation:
                raise ValueError("No matching run to stop.")
            fields.update(target_run_id=run.get("run_id"), target_turn_id=run.get("turn_id"))
        if action == "delete":
            fields.update(warnings=["This permanently deletes the chat and its history."])
        fields.update(work_summary=summary[:160], fit_rationale=summary)
        card = await self.offer(proposal.model_copy(update=fields), SourceOrigin.from_origin(ctx.source_state))
        return card.model_dump_json()

    async def _manage(self, p: WorkProposalPayload) -> None:
        from kohaku.agent.run_control import RunStopTarget
        from kohaku.webui.sidebar_state import set_chat_archived

        origin = p.expected_origin
        if not origin or not p.destination_assignment_id or not self.mutations:
            raise LaunchHeldError("Action unavailable")
        from kohaku.webui.home_history import is_archived

        key = origin.session_key
        if is_archived(key):
            raise LaunchHeldError("Home history is read-only")
        assignment = await self.store.get_assignment(p.destination_assignment_id)
        saved = self.sessions.read_saved_source_metadata(key)
        if (not assignment or not assignment.active or assignment.revision != p.assignment_revision
                or assignment.origin != origin or not saved or not origin.same_origin(saved.state)
                or not saved.webui or (self.home_key and key == self.home_key())):
            raise LaunchHeldError("Chat changed")
        if p.chat_action == "stop" and p.target_turn_id and p.target_run_id:
            target = RunStopTarget(key.removeprefix("websocket:"), origin.incarnation,
                                   p.target_turn_id, p.target_run_id)
            if not await self.runtime.agent.stop_run_target(target):
                raise LaunchHeldError("Run changed")
        elif p.chat_action in {"archive", "restore"}:
            archived = p.chat_action == "archive"
            await self.mutations.archive_assignment(
                operation_id=p.proposal_id, project_id=assignment.project_id,
                assignment_id=assignment.id, archived=archived, expected_revision=assignment.revision,
            )
            set_chat_archived(key, archived)
        elif p.chat_action == "link" and p.link_project_id:
            await self.mutations.attach_assignment(
                operation_id=p.proposal_id, project_id=p.link_project_id, role=assignment.role,
                session_key=key, expected_origin=origin,
            )
        elif p.chat_action == "delete" and self.delete_chat and p.start_revision is not None:
            if (self.runtime.agent.run_control.active_run(key) or saved.has_execution_lease
                    or not self.delete_chat(origin, p.start_revision)):
                raise LaunchHeldError("Review this chat in the app before deleting it")
        else:
            raise LaunchHeldError("Action unavailable")

    async def offer(self, proposal: WorkProposalPayload, source: SourceOrigin) -> WorkProposalPayload:
        """Freeze the exact action before the owner sees it."""
        pid = proposal.project_id
        project = await self.store.get_project(pid) if pid else None
        reason = None
        fresh = proposal.mode == "start_fresh"
        auto = False
        choice = proposal.model_choice
        if pid and (not project or project.archived):
            reason = "The project is unavailable."
        elif proposal.chat_action:
            auto = False
        elif not fresh and not proposal.step_id:
            reason = proposal.warnings[-1] if proposal.warnings else "Check the destination session."
        elif (fresh and not choice) or not proposal.instruction:
            reason = "The proposal needs a model and an instruction."
        elif choice and (choice.scope != "this_action" or not choice.matches_requested_locality):
            reason = "Ask for a model that is available for this action."
        elif not fresh and proposal.expected_origin:
            from kohaku.projects.reuse_policy import extract_workspace_scope_fields

            origin = proposal.expected_origin
            target = self.sessions.read_saved_source_metadata(origin.session_key)
            if not target or not proposal.expected_origin.same_origin(target.state):
                reason = "The session changed. Ask for a new proposal."
            else:
                root = (extract_workspace_scope_fields(target.workspace_scope)[0]
                        if target.workspace_scope_present else self.sessions.workspace)
                proposal = proposal.model_copy(update={
                    "workspace_scope": proposal.workspace_scope.model_copy(
                        update={"folder_path": str(root) if root else None}
                    )
                })
                sandbox = await asyncio.to_thread(self.runtime.approval.sandbox, origin)
                if not sandbox:
                    proposal = proposal.model_copy(update={
                        "full_access": True,
                        "warnings": [*proposal.warnings, "Full access or unknown access. Review before sending."],
                    })
                auto = sandbox and self.runtime.approval.enabled()
        elif fresh:
            assert choice
            folder = proposal.workspace_scope.folder_path or str(self.sessions.workspace)
            role = proposal.role or await self._next_role(pid)
            slots = await self.store.list_assignments(project_id=pid, active_only=True) if pid else []
            old = next((a for a in slots if a.role == role), None)
            proposal = proposal.model_copy(update={
                "workspace_scope": proposal.workspace_scope.model_copy(update={"folder_path": folder}),
                "replacement": old.role if old else None,
            })
            try:
                draft = _Draft(
                    operation_id=proposal.proposal_id, project_id=pid, kind="session",
                    workspace=folder, branch=None, role=role, title=proposal.destination_label or role,
                    preset=choice.preset, effort=choice.reasoning_effort,
                    proposal_id=proposal.proposal_id,
                    predecessor=Predecessor(
                        assignment_id=old.id, revision=old.revision, origin=old.origin,
                    ) if old else None,
                )
                row = await self._save(project, draft)
                request = _Preview.model_validate_json(row["preview"]).request
                if not request or request.choice.config_fingerprint != choice.config_fingerprint:
                    reason = "The model changed. Ask for a new proposal."
            except (LaunchHeldError, OSError, ValueError):
                reason = "Check the project folder and model before starting a session."
            auto = not reason and await self._auto_start(proposal)
        proposal = proposal.model_copy(update={
            "managed": True, "blocked_reason": reason, "workspace_conflict": None,
        })
        await self.store.run_write(lambda c: c.execute(
            """INSERT INTO work_proposals(id,project_id,source,payload,state,expires_at,reason)
               VALUES(?,?,?,?,'pending',unixepoch()+900,?)""",
            (proposal.proposal_id, pid, source.model_dump_json(), proposal.model_dump_json(), reason),
        ).rowcount)
        if auto:
            await self.decide(pid, proposal.proposal_id, "accept", automatic=True)
            return proposal.model_copy(update={"sending": True})
        self.runtime.invalidator.notify_work_changed(project_id=pid)
        return proposal

    async def _auto_start(self, proposal: WorkProposalPayload) -> bool:
        archived = frozenset(
            a.origin.session_key for a in await self.store.list_assignments(active_only=True)
            if a.archived_at is not None
        )
        return await asyncio.to_thread(
            self.runtime.approval.can_automate, "start", folder=proposal.workspace_scope.folder_path,
            replacement=bool(proposal.replacement), archived=archived,
        )

    async def decide(
        self, pid: str | None, key: str, decision: str, *, automatic: bool = False
    ) -> dict[str, Any]:
        """One durable claim across owner devices. A disconnect cannot cancel delivery."""
        scope = decision.removeprefix("override:") if decision.startswith("override:") else None
        if decision not in {"accept", "dismiss", "retry"} and not scope:
            raise ValueError("Invalid proposal decision")
        state = "dismissed" if decision == "dismiss" else "sending"

        home = self.home_key() if self.home_key else None

        current = self.sessions.read_saved_source_metadata(home) if home else None

        def claim(c: sqlite3.Connection) -> sqlite3.Row:
            row = c.execute("SELECT * FROM work_proposals WHERE id=?", (key,)).fetchone()
            if not row or (pid is not None and row["project_id"] != pid) or (
                self.home_key and (not current or self.home_key() != home or
                                   not SourceOrigin.model_validate_json(row["source"]).same_origin(current.state))
            ):
                raise LaunchHeldError("Proposal unavailable")
            if row["state"] == "pending" or (row["state"] == "uncertain" and state == "dismissed"):
                if state == "sending":
                    conflict = json.loads(row["payload"]).get("workspace_conflict")
                    if row["expires_at"] <= time.time() or (row["reason"] and not conflict):
                        raise LaunchHeldError("Ask for a new proposal")
                    if (scope or decision == "retry") and (
                        automatic or not conflict or (scope and scope != conflict["scope"])
                    ):
                        raise LaunchHeldError("Review the current workspace conflict")
                c.execute("UPDATE work_proposals SET state=?, reason=NULL WHERE id=?", (state, key))
            elif row["state"] != state and not (state == "sending" and row["state"] == "accepted"):
                raise LaunchHeldError("The proposal changed")
            return row

        row = await self.store.run_write(claim)
        pid = row["project_id"]
        if state == "dismissed" and (held := json.loads(row["payload"]).get("held_action")):
            await self.runtime.dispatcher.withdraw_dispatch(
                operation_id="withdraw_" + key, project_id=pid, action_id=held,
            )
        if state == "sending" and row["state"] == "pending":
            self.runtime.spawn(self._deliver_proposal(row, automatic, scope))
        self.runtime.invalidator.notify_work_changed(project_id=pid)
        return {"project_id": pid, "proposal_id": key, "state": state if row["state"] in ("pending", "uncertain") else row["state"]}

    async def _deliver_proposal(
        self, row: sqlite3.Row, automatic: bool, scope: str | None = None,
    ) -> None:
        from kohaku.projects.assistant_tools import WorkProposalPayload, WorkspaceConflictNotice
        from kohaku.projects.dispatcher import DispatchError, HomeConsent, WorkspaceConflictError

        key, pid = str(row["id"]), row["project_id"]
        reason = None
        uncertain = False
        notice = None
        try:
            p = WorkProposalPayload.model_validate_json(row["payload"])
            source = SourceOrigin.model_validate_json(row["source"])
            # Home itself can hold a writer lease while it presents the proposal.
            if p.mode == "start_fresh" or (automatic and p.timing):
                async with asyncio.timeout(60):
                    while self.runtime.agent.run_control.active_run(source.session_key):
                        await asyncio.sleep(0.25)
            if self.home_key and self.home_key() != source.session_key:
                raise LaunchHeldError("Home changed")
            meta = self.sessions.read_saved_source_metadata(source.session_key)
            if not meta or not source.same_origin(meta.state) or row["expires_at"] <= time.time():
                raise LaunchHeldError("Proposal expired")
            if p.chat_action:
                if automatic:
                    raise LaunchHeldError("Owner approval needed")
                await self._manage(p)
                await self.store.run_write(lambda c: c.execute(
                    "UPDATE work_proposals SET state='accepted' WHERE id=? AND state='sending'", (key,),
                ).rowcount)
                self.runtime.invalidator.notify_work_changed(project_id=pid)
                return
            if p.timing:
                p = self.route(p)
            assignment, revision = p.destination_assignment_id, p.assignment_revision
            origin = p.expected_origin
            mode = {"steer_active": "steer", "queue_next_turn": "next_turn"}.get(p.mode, "start")
            if p.mode == "start_fresh":
                preview = await self._row(pid, key)
                project = await self.store.get_project(pid) if pid else None
                if not preview or (pid and (not project or project.archived)):
                    raise LaunchHeldError("Project changed")
                if preview["state"] != "ready":
                    draft = _Preview.model_validate_json(preview["preview"]).draft
                    excluded = draft.predecessor.assignment_id if draft.predecessor else None
                    inventory = await self.runtime.writers()
                    siblings = [a.id for a in await self.store.list_assignments(active_only=True)
                                if a.id != excluded]
                    assessment = await asyncio.to_thread(
                        assess_checkout_overlap, draft.workspace, inventory.writers_for(siblings),
                    )
                    if assessment.status != "safe" and (not scope or scope != assessment.signature):
                        raise WorkspaceConflictError(assessment)
                if automatic and not await self._auto_start(p):
                    await self.store.run_write(lambda c: c.execute(
                        "UPDATE work_proposals SET state='pending' WHERE id=? AND state='sending'", (key,),
                    ).rowcount)
                    self.runtime.invalidator.notify_work_changed(project_id=pid)
                    return
                await self._confirm(project, _Confirmation(
                    operation_id=key, project_id=pid, preview_id=key, digest=preview["digest"],
                ), False)
                linked = await self.store.run_read(lambda c: c.execute(
                    "SELECT successor_id FROM launch_reservations WHERE request_id=? AND project_id IS ? AND state='linked'",
                    (key, pid),
                ).fetchone())
                successor = await self.store.get_assignment(linked[0]) if linked else None
                if not successor or not successor.active:
                    raise LaunchHeldError("Session unavailable")
                assignment, revision, origin = successor.id, successor.revision, successor.origin
            if p.held_action:
                withdrawn = await self.runtime.dispatcher.withdraw_dispatch(
                    operation_id="withdraw_" + key, project_id=pid, action_id=p.held_action,
                )
                if withdrawn["status"] != "withdrawn":
                    raise LaunchHeldError("Held message changed")
            receipt = await self.runtime.dispatcher.confirm_dispatch(
                home_consent=HomeConsent(automatic, p.full_access),
                project_id=pid, operation_id="dispatch_" + key, step_id=key,
                expected_start_revision=p.start_revision,
                allow_manual_overlap_override=bool(scope), confirmed_scope=scope,
                step_revision=p.step_revision or 1, assignment_id=assignment,
                assignment_revision=revision, expected_origin=origin,
                mode=mode,
                instruction=p.instruction,
                model_binding=p.model_choice.model_dump() if p.model_choice else None,
                target_turn_id=p.target_turn_id, target_run_id=p.target_run_id,
                predecessor_turn_id=p.predecessor_turn_id,
            )
            if receipt["status"] == "rejected":
                reason = "The session rejected the instruction. Check the session in Projects."
        except WorkspaceConflictError as exc:
            assessment = exc.assessment
            labels = dict.fromkeys(w.label for w in assessment.conflicting_writers if w.label)
            notice = WorkspaceConflictNotice(scope=assessment.signature, label=", ".join(labels))
            if not notice.scope:
                reason = "Kohaku cannot verify the active work or its folder. Check Projects and retry."
        except DispatchError as exc:
            if exc.code == "checkout_overlap_refused":
                notice = WorkspaceConflictNotice(scope=None, label="")
            reason = {
                "checkout_overlap_refused": "The project sessions changed. Retry the workspace check.",
                "origin_mismatch": "The destination changed. Ask for a new proposal.",
                "model_binding_changed": "The model changed. Ask for a new proposal.",
                "stale_required_input": "The project changed. Ask for a new proposal.",
            }.get(exc.code, "Dispatch stopped. Check the session in Projects.")
        except LaunchHeldError:
            reason = "The chat or its conditions changed. Review the chat and its automations in the app."
        except Exception:
            uncertain = True
            logger.exception("Project dispatch needs review for {}", key)
            reason = "Kohaku could not confirm delivery. Check the session in Projects."
        state = "uncertain" if uncertain else "pending" if reason or notice else "accepted"
        await self.store.run_write(lambda c: c.execute(
            """UPDATE work_proposals SET state=?, reason=?,
               payload=json_set(payload, '$.workspace_conflict', json(?)) WHERE id=?""",
            (state, reason, notice.model_dump_json() if notice else "null", key),
        ).rowcount)
        self.runtime.invalidator.notify_work_changed(project_id=pid)

    def _roots(self, project: ProjectRecord) -> list[str]:
        return project.workspace_refs or [str(self.sessions.workspace)]

    async def _row(self, project: str | None, key: str) -> sqlite3.Row | None:
        return await self.store.run_read(
            lambda c: c.execute(
                "SELECT * FROM creation_previews WHERE project_id IS ? AND id=?", (project, key)
            ).fetchone()
        )

    async def _checkout(self, project: ProjectRecord, key: str) -> WorktreePreview:
        row = await self._row(project.id, key)
        if not row or row["state"] != "ready" or row["project_revision"] != project.revision:
            raise LaunchHeldError("Checkout unavailable")
        tree = _Preview.model_validate_json(row["preview"]).tree
        if not tree or str(tree.source) not in self._roots(project):
            raise LaunchHeldError("Checkout source changed")
        await asyncio.to_thread(
            reconcile_worktree, tree, actor_id=self.owner.installation, confirmed_digest=tree.digest
        )
        return tree

    async def _next_role(self, project_id: str | None) -> str:
        """Name a session the owner started without a role. Past names stay unique."""
        rows = await self.store.run_read(lambda c: c.execute(
            """SELECT role FROM assignments WHERE project_id IS ?
               UNION SELECT role FROM launch_reservations WHERE project_id IS ?""",
            (project_id, project_id),
        ).fetchall())
        taken = {str(row["role"]) for row in rows}
        number = 1
        while f"Session {number}" in taken:
            number += 1
        return f"Session {number}"

    async def _prepare(self, project: ProjectRecord | None, draft: _Draft) -> _Preview:
        # Without a folder, start in the project's primary folder (never infer from multi-ref order).
        if not project and (draft.kind != "session" or draft.checkout_id or draft.predecessor):
            raise LaunchHeldError("This action needs a Project")
        if draft.workspace:
            root = Path(draft.workspace)
        elif project is not None:
            primary = project.resolved_primary_workspace
            if primary is not None:
                root = Path(primary)
            elif len(project.workspace_refs) > 1:
                raise LaunchHeldError(
                    "Project has multiple folders and no primary folder; select a folder explicitly"
                )
            else:
                root = self.sessions.workspace
        else:
            root = self.sessions.workspace
        checkout = None
        if project and draft.checkout_id and draft.kind == "session":
            checkout = await self._checkout(project, draft.checkout_id)
            if root != checkout.destination:
                raise LaunchHeldError("Checkout mismatch")
        elif project and str(root) not in self._roots(project) and not (
            draft.proposal_id and any(root.is_relative_to(ref) for ref in project.workspace_refs)
        ):
            raise LaunchHeldError("Select an existing project folder")
        preview = _Preview(draft=draft, revision=project.revision if project else 1, directory=_directory(root))
        if draft.kind == "worktree":
            if not draft.branch or draft.checkout_id:
                raise ValueError("Branch required")
            preview.tree = await asyncio.to_thread(
                preview_worktree,
                owner_id=self.owner.installation,
                source=root,
                destination=root.with_name(f"{root.name}-{draft.branch}"),
                branch=draft.branch,
            )
        else:
            choice = resolve_routing_choice(
                self.runtime.config,
                preset_name=draft.preset,
                reasoning_effort=draft.effort,
                scope="session_default",
            )
            preview.request = LaunchRequest(
                request_id=draft.operation_id,
                project_id=draft.project_id,
                role=draft.role or await self._next_role(draft.project_id),
                title=draft.title,
                choice=choice,
                workspace=str(root),
                worktree_branch=checkout.branch if checkout else None,
                predecessor=draft.predecessor,
            )
        return preview

    async def _save(self, project: ProjectRecord | None, draft: _Draft) -> sqlite3.Row:
        row = await self._row(draft.project_id, draft.operation_id)
        if not row:
            preview = await self._prepare(project, draft)

            def save(c: sqlite3.Connection) -> None:
                now = int(time.time())
                c.execute(
                    "DELETE FROM creation_previews WHERE state='preview' AND created_at<?",
                    (now - 900,),
                )
                c.execute(
                    """INSERT OR IGNORE INTO creation_previews
                    (id,project_id,project_revision,kind,digest,preview,state,created_at)
                    VALUES(?,?,?,?,?,?,'preview',?)""",
                    (
                        draft.operation_id,
                        draft.project_id,
                        preview.revision,
                        draft.kind,
                        preview.digest,
                        preview.model_dump_json(),
                        now,
                    ),
                )

            await self.store.run_write(save)
            row = await self._row(draft.project_id, draft.operation_id)
        if not row or _Preview.model_validate_json(row["preview"]).draft != draft:
            raise OperationPayloadConflictError("Preview changed")
        return row

    @staticmethod
    def _claim(c: sqlite3.Connection, preview: _Preview) -> None:
        if preview.draft.proposal_id:
            if not c.execute(
                "SELECT 1 FROM work_proposals WHERE id=? AND state='sending'",
                (preview.draft.proposal_id,),
            ).fetchone():
                raise LaunchHeldError("Confirmation unavailable")
        # Rejections before reservation must not leave phantom recovery cards.
        changed = c.execute(
            """UPDATE creation_previews SET state='pending'
               WHERE id=? AND digest=? AND state='preview' AND created_at>=?
               AND (project_id IS NULL OR EXISTS (SELECT 1 FROM projects WHERE id=? AND revision=? AND NOT archived))""",
            (
                preview.draft.operation_id,
                preview.digest,
                int(time.time()) - 900,
                preview.draft.project_id,
                preview.revision,
            ),
        ).rowcount
        if not changed:
            raise LaunchHeldError("Confirmation expired or already submitted")

    async def _lifecycle(self, preview: _Preview) -> SessionLifecycle:
        req = preview.request
        assert req
        runtime = self.runtime
        agent = runtime.agent
        processes = await runtime.processes.active_writer_roots()
        children = agent.delegated_writer_roots()

        def settled(origin: SourceOrigin) -> bool:
            key = origin.session_key
            return not (
                children is None
                or key in children
                or agent.run_control.active_run(key)
                or agent.pending_approvals_for_key(key)
                or agent.subagents.get_running_count_by_session(key)
                or websocket_turn_reserved(key.removeprefix("websocket:"))
                or any(owner is None or owner == key for owner, _ in processes)
            )

        def authorize(
            owner: LaunchOwner, request: LaunchRequest, origin: SourceOrigin | None
        ) -> WorkspaceScope:
            if (
                owner != self.owner
                or request != req
                or request.inputs
                or _directory(Path(req.workspace)) != preview.directory
            ):
                raise LaunchHeldError("Scope changed")
            return validate_workspace_scope_payload(
                {"project_path": req.workspace, "access_mode": "restricted"},
                default_workspace=self.sessions.workspace,
                default_restrict_to_workspace=True,
            )

        lifecycle = SessionLifecycle(
            self.store,
            SessionAllocator(self.sessions),
            config=lambda: runtime.config,
            visible=lambda owner, request, origin: owner == self.owner and request == req,
            authorize=authorize,
            settled=settled,
        )
        return lifecycle

    async def _launch(self, preview: _Preview, recover: bool) -> None:
        lifecycle = await self._lifecycle(preview)
        req = preview.request
        assert req
        if not recover:
            await lifecycle.reserve(
                self.owner, req, claim_preview=lambda c: self._claim(c, preview)
            )
        result = await lifecycle.reconcile(self.owner, req.request_id)
        if result.state != "linked":
            raise LaunchHeldError("Launch abandoned")

    async def _writers(self) -> list[Writer]:
        inventory = await self.runtime.writers()
        active = set(self.runtime.agent.run_control.active_keys())
        writers = list(inventory.others)
        for assignment in await self.store.list_assignments(active_only=True):
            key = assignment.origin.session_key
            meta = self.sessions.read_saved_source_metadata(key)
            if key in active or meta is None or meta.has_execution_lease:
                writers.append(Writer(key, inventory.assignments.get(assignment.id), "assignment"))
        return writers

    async def _create_tree(self, preview: _Preview) -> None:
        tree = preview.tree
        assert tree
        writers = await self._writers()
        await asyncio.to_thread(
            create_worktree,
            tree,
            actor_id=self.owner.installation,
            confirmed_digest=tree.digest,
            writers=lambda: writers,
            claim_preview=lambda: self.store.run_write_sync(lambda c: self._claim(c, preview)),
        )

    async def _confirm(
        self, project: ProjectRecord | None, body: _Confirmation, recover: bool
    ) -> sqlite3.Row:
        row = await self._row(body.project_id, body.preview_id)
        if not row or body.digest != row["digest"]:
            raise OperationPayloadConflictError("Confirmation mismatch")
        preview = _Preview.model_validate_json(row["preview"])
        if preview.digest != body.digest or preview.revision != (project.revision if project else 1):
            raise LaunchHeldError("Review the updated project")
        if row["state"] == "ready":
            return row
        tree = preview.tree
        if recover and row["state"] != "pending":
            raise LaunchHeldError("No pending confirmation")
        if not recover and row["state"] != "preview":
            raise LaunchHeldError("Already submitted. Reconcile the existing request.")
        try:
            if tree:
                if recover:
                    await asyncio.to_thread(
                        reconcile_worktree, tree, actor_id=self.owner.installation,
                        confirmed_digest=tree.digest,
                    )
                else:
                    await self._create_tree(preview)
            else:
                if project and preview.draft.checkout_id:
                    await self._checkout(project, preview.draft.checkout_id)
                await self._launch(preview, recover)
            await self.store.run_write(lambda c: c.execute(
                """UPDATE creation_previews SET state='ready' WHERE id=? AND digest=?
                   AND state='pending'""", (body.preview_id, body.digest),
            ).rowcount)
            result = await self._row(body.project_id, body.preview_id)
            assert result
            return result
        except BaseException:
            if tree:
                # Exception text can contain paths or secrets. Persist a reason code.
                await asyncio.shield(self._fail_preview(row, "creation_interrupted"))
            raise

    async def _fail_preview(self, row: sqlite3.Row, reason: str) -> None:
        await self.store.run_write(lambda c: c.execute(
            """UPDATE creation_previews SET state='failed',failure_reason=?
               WHERE id=? AND project_id IS ? AND digest=? AND state='pending'""",
            (reason, row["id"], row["project_id"], row["digest"]),
        ).rowcount)

    @staticmethod
    def _worktree_in_use(c: sqlite3.Connection, row: sqlite3.Row, tree: WorktreePreview) -> bool:
        # A tree preview never launches a worker itself. Session drafts select it
        # through checkout_id; those drafts' operation IDs become request_id.
        # Include workspace matches so missing/replaced draft links fail closed.
        launches = c.execute(
            """SELECT l.*,json_extract(p.preview,'$.draft.checkout_id') AS checkout_id,
               json_extract(l.confirmed_json,'$.workspace') AS workspace,
               json_extract(l.confirmed_json,'$.worktree_branch') AS branch
               FROM launch_reservations l
               LEFT JOIN creation_previews p ON p.id=l.request_id AND p.project_id IS l.project_id
               WHERE json_extract(p.preview,'$.draft.checkout_id')=?
                  OR json_extract(l.confirmed_json,'$.workspace')=?
                  OR (l.request_id=? AND l.project_id IS ?)""",
            (row["id"], str(tree.destination), row["id"], row["project_id"]),
        ).fetchall()
        missing = c.execute(
            """SELECT 1 FROM creation_previews p
               LEFT JOIN launch_reservations l ON l.request_id=p.id AND l.project_id IS p.project_id
               WHERE json_extract(p.preview,'$.draft.checkout_id')=?
               AND p.state IN ('pending','ready') AND l.identity IS NULL LIMIT 1""",
            (row["id"],),
        ).fetchone()
        if missing:
            return True
        for launch in launches:
            if launch["state"] == "abandoned":
                continue
            if (launch["checkout_id"] != row["id"] or launch["workspace"] != str(tree.destination)
                    or launch["branch"] != tree.branch or launch["state"] != "linked"
                    or not launch["successor_id"] or not launch["session_key"]):
                return True
            successor = c.execute(
                "SELECT 1 FROM assignments WHERE id=? AND project_id IS ? AND session_key=?",
                (launch["successor_id"], launch["project_id"], launch["session_key"]),
            ).fetchone()
            if not successor or c.execute(
                "SELECT 1 FROM assignments WHERE active=1 AND (id=? OR session_key=?) LIMIT 1",
                (launch["successor_id"], launch["session_key"]),
            ).fetchone():
                return True
        return False

    async def _remove_tree(self, row: sqlite3.Row, body: _Confirmation) -> dict[str, Any]:
        digest = canonical_payload_digest(body.model_dump())

        def replay(c: sqlite3.Connection) -> OperationReceipt | None:
            return find_replay_receipt_in_tx(
                c, operation_id=body.operation_id, operation_kind="projects.worktree.remove",
                actor_kind="owner", actor_id=self.owner.installation,
                payload_digest=digest, project_id=body.project_id,
            )

        receipt = await self.store.run_read(replay)
        if receipt:
            return receipt.result
        preview = _Preview.model_validate_json(row["preview"])
        tree = preview.tree
        if tree is None or row["state"] != "ready":
            raise LaunchHeldError("Only a created worktree can be removed")
        if await self.store.run_read(lambda c: self._worktree_in_use(c, row, tree)):
            raise WorktreeInUseError("A worker launch still owns this worktree")
        writers = await self._writers()
        # Git may take a while to delete a large checkout. Never hold the store
        # write lock across it: worker reports would time out on the busy lock.
        # The guarded removal re-verifies ownership, writers and cleanliness; a
        # retry after a lost receipt returns "already_removed".
        result = await asyncio.to_thread(
            remove_worktree, tree, actor_id=self.owner.installation,
            confirmed_digest=tree.digest, writers=lambda: writers,
        )
        view = dict(self._view(row), worktree=result, operation_id=body.operation_id)

        def record(c: sqlite3.Connection) -> dict[str, Any]:
            prior = replay(c)
            if prior:
                return prior.result
            return record_receipt_in_tx(
                c, operation_id=body.operation_id, operation_kind="projects.worktree.remove",
                actor_kind="owner", actor_id=self.owner.installation,
                payload_digest=digest, project_id=body.project_id, result=view,
            ).result

        return await self.store.run_write(record)

    async def _exit(self, action: str, body: _Confirmation) -> dict[str, Any]:
        row = await self._row(body.project_id, body.preview_id)
        if not row or row["digest"] != body.digest:
            raise OperationPayloadConflictError("Confirmation mismatch")
        preview = _Preview.model_validate_json(row["preview"])
        if preview.digest != body.digest or preview.draft.project_id != body.project_id:
            raise OperationPayloadConflictError("Preview identity changed")
        if action == "projects.worktree.remove":
            return await self._remove_tree(row, body)
        # Exits use the original confirmed identity, never current authorization,
        # project revision, directory availability or model configuration.
        if action == "projects.launch.abandon":
            req = preview.request
            if req is None:
                raise LaunchHeldError("No launch reservation")

            def refuse(*_: object) -> WorkspaceScope:
                raise PermissionError("Exit does not authorize a launch")

            lifecycle = SessionLifecycle(
                self.store, SessionAllocator(self.sessions), config=lambda: self.runtime.config,
                visible=lambda owner, request, origin: owner == self.owner and request == req,
                authorize=refuse,
                settled=lambda _: False,
            )
            result = await lifecycle.abandon(self.owner, req.request_id)
            return dict(self._view(row), allocation=result.state, operation_id=body.operation_id)
        if preview.tree is None or row["state"] not in ("pending", "failed", "discarded"):
            raise LaunchHeldError("Preview cannot be discarded")
        if row["state"] != "discarded":
            await asyncio.to_thread(
                discard_worktree, preview.tree, actor_id=self.owner.installation,
                confirmed_digest=preview.tree.digest,
            )
            await self.store.run_write(lambda c: c.execute(
                """UPDATE creation_previews SET state='discarded' WHERE id=? AND digest=?
                   AND state IN ('pending','failed')""", (body.preview_id, body.digest),
            ).rowcount)
        return dict(self._view(row), state="discarded", operation_id=body.operation_id)

    async def startup_sweep(self) -> None:
        """Observe interrupted effects, never allocate a chat or create a worktree."""
        launches = await self.store.run_read(lambda c: c.execute(
            """SELECT l.*,p.preview FROM launch_reservations l
               LEFT JOIN creation_previews p ON p.id=l.request_id AND p.project_id IS l.project_id
               WHERE l.state='unknown'"""
        ).fetchall())
        for row in launches:
            try:
                if row["preview"]:
                    lifecycle = await self._lifecycle(_Preview.model_validate_json(row["preview"]))
                else:
                    # A missing confirmation cannot authorize a link. Definite
                    # absence still frees the reservation; a found chat stays held.
                    def refuse(*_: object) -> WorkspaceScope:
                        raise LaunchHeldError("Confirmation unavailable")

                    lifecycle = SessionLifecycle(
                        self.store, SessionAllocator(self.sessions), config=lambda: self.runtime.config,
                        visible=lambda owner, request, origin: True, authorize=refuse, settled=lambda _: False,
                    )
                await lifecycle.sweep_unknown(str(row["request_id"]))
                await self.store.run_write(lambda c: c.execute(
                    """UPDATE creation_previews SET state='ready'
                       WHERE id=? AND project_id IS ? AND kind='session' AND state='pending'
                       AND EXISTS (SELECT 1 FROM launch_reservations WHERE identity=? AND state='linked')""",
                    (row["request_id"], row["project_id"], row["identity"]),
                ).rowcount)
            except Exception:
                logger.warning("Launch startup recovery requires owner review")
        rows = await self.store.run_read(lambda c: c.execute(
            "SELECT * FROM creation_previews WHERE kind='worktree' AND state='pending'"
        ).fetchall())
        for row in rows:
            try:
                tree = _Preview.model_validate_json(row["preview"]).tree
                assert tree
                exists = await asyncio.to_thread(worktree_receipt_exists, tree)
                if not exists:
                    await self._fail_preview(row, "receipt_missing")
                    continue
                try:
                    await asyncio.to_thread(
                        reconcile_worktree, tree, actor_id=self.owner.installation,
                        confirmed_digest=tree.digest,
                    )
                except Exception:
                    await self._fail_preview(row, "worktree_unverified")
                    # Fails closed for nonempty, replaced or out-of-root directories.
                    await asyncio.to_thread(
                        discard_worktree, tree, actor_id=self.owner.installation,
                        confirmed_digest=tree.digest,
                    )
                else:
                    await self.store.run_write(lambda c: c.execute(
                        """UPDATE creation_previews SET state='ready' WHERE id=? AND digest=?
                           AND state='pending'""", (row["id"], row["digest"]),
                    ).rowcount)
            except Exception:
                logger.warning("Worktree startup recovery requires owner review")

    @staticmethod
    def _view(row: sqlite3.Row) -> dict[str, Any]:
        p = _Preview.model_validate_json(row["preview"])
        item: dict[str, Any] = dict(
            preview_id=row["id"],
            digest=row["digest"],
            state=row["state"],
            failure_reason=row["failure_reason"],
            kind=row["kind"],
            workspace=p.request.workspace if p.request else p.draft.workspace,
        )
        if p.tree:
            item.update(
                branch=p.tree.branch,
                destination=str(p.tree.destination),
                base=p.tree.base_commit,
                notice=p.tree.notice,
            )
        if p.request:
            r = p.request
            item.update(
                title=r.title,
                role=r.role,
                preset=r.choice.preset,
                model=r.choice.locality_disclosure,
                effort=r.choice.reasoning_effort,
                replaces=r.predecessor.origin.session_key if r.predecessor else None,
            )
        return item

    async def detail(self, project_id: str) -> dict[str, Any]:
        project = await self.store.get_project(project_id)
        if not project:
            return dict(roots=[], presets=[], items=[])
        rows = await self.store.run_read(
            lambda c: c.execute(
                """SELECT p.*,l.state AS allocation,l.session_key FROM creation_previews p
               LEFT JOIN launch_reservations l ON p.id=l.request_id AND l.installation=?
               AND l.principal='owner' WHERE p.project_id IS ? AND
               (p.state IN ('pending','failed') OR (p.state='ready' AND p.kind='worktree'))
               ORDER BY p.created_at DESC""",
                (self.owner.installation, project_id),
            ).fetchall()
        )
        items: list[dict[str, Any]] = []
        for row in rows:
            item = dict(self._view(row), allocation=row["allocation"], session_key=row["session_key"])
            tree = _Preview.model_validate_json(row["preview"]).tree
            if row["state"] == "ready" and tree is not None:
                present = os.path.lexists(tree.destination)
                in_use = await self.store.run_read(
                    lambda c, row=row, tree=tree: self._worktree_in_use(c, row, tree)
                )
                item.update(
                    worktree_path=str(tree.destination), worktree_branch=tree.branch,
                    worktree_present=present, worktree_removable=present and not in_use,
                    # Launches accept only checkouts confirmed at the current revision.
                    worktree_launchable=present and row["project_revision"] == project.revision,
                )
            items.append(item)
        return dict(
            roots=[] if project.archived else self._roots(project),
            presets=[] if project.archived else sorted({"default", *self.runtime.config.model_presets}),
            items=items,
        )

    async def execute(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        if action not in {
            "projects.creation.preview",
            "projects.creation.confirm",
            "projects.creation.reconcile",
            "projects.launch.abandon",
            "projects.worktree.discard",
            "projects.worktree.remove",
        }:
            raise ValueError("Unknown creation action")
        draft = _Draft.model_validate(payload) if action == "projects.creation.preview" else None
        body = draft or _Confirmation.model_validate(payload)
        if draft and draft.proposal_id:
            raise LaunchHeldError("Refresh Home to confirm the proposal")
        if action == "projects.creation.confirm" and isinstance(body, _Confirmation):
            if await self.store.run_read(lambda c: c.execute(
                "SELECT 1 FROM work_proposals WHERE id=?", (body.preview_id,)
            ).fetchone()):
                raise LaunchHeldError("Use the proposal confirmation")
        if action in {"projects.launch.abandon", "projects.worktree.discard", "projects.worktree.remove"}:
            assert isinstance(body, _Confirmation)
            try:
                return await self._exit(action, body)
            finally:
                self.runtime.invalidator.notify_work_changed(project_id=body.project_id)
        if not body.project_id:
            raise LaunchHeldError("Standalone launches require a Home card")
        project = await self.store.get_project(body.project_id)
        if not project or project.archived:
            raise LaunchHeldError("Project unavailable")
        try:
            if isinstance(body, _Draft):
                row = await self._save(project, body)
            else:
                row = await self._confirm(project, body, action == "projects.creation.reconcile")
        except (OSError, subprocess.SubprocessError) as exc:
            raise LaunchHeldError("Unable to verify checkout or session storage") from exc
        finally:
            if not draft:
                self.runtime.invalidator.notify_work_changed(project_id=project.id)
        view = dict(self._view(row), operation_id=body.operation_id)
        if row["kind"] == "session":
            launch = await self.store.run_read(
                lambda c: c.execute(
                    """SELECT state AS allocation, session_key FROM launch_reservations
                    WHERE request_id=? AND installation=? AND principal='owner'""",
                    (row["id"], self.owner.installation),
                ).fetchone()
            )
            if launch is not None:
                view["allocation"] = launch["allocation"]
                view["session_key"] = launch["session_key"]
        return view
