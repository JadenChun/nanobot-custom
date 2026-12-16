"""Owner-only preview, explicit confirmation and recovery for Projects."""

from __future__ import annotations

import asyncio
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator

from kohaku.projects.checkout_overlap import Writer
from kohaku.projects.lifecycle import (
    LaunchHeldError,
    LaunchOwner,
    LaunchRequest,
    Predecessor,
    SessionLifecycle,
)
from kohaku.projects.model_routing import resolve_routing_choice
from kohaku.projects.models import ProjectRecord, SourceOrigin
from kohaku.projects.receipts import OperationPayloadConflictError, canonical_payload_digest
from kohaku.projects.request_limits import origin_field_error
from kohaku.projects.worktree import (
    WorktreePreview,
    create_worktree,
    discard_worktree,
    preview_worktree,
    reconcile_worktree,
    worktree_receipt_exists,
)
from kohaku.security.workspace_access import WorkspaceScope, validate_workspace_scope_payload
from kohaku.session.allocation import SessionAllocator
from kohaku.session.webui_turns import websocket_turn_reserved

if TYPE_CHECKING:
    from kohaku.projects.gateway_dispatch import GatewayDispatch


class _Draft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    operation_id: str = Field(min_length=1, max_length=128)
    project_id: str = Field(max_length=128)
    kind: Literal["session", "worktree"]
    workspace: str = Field(max_length=4096)
    branch: str | None = Field(None, max_length=64, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
    checkout_id: str | None = Field(default=None, max_length=128)
    role: str = Field(default="", max_length=512)
    title: str = Field(default="", max_length=512)
    preset: str = Field(default="default", max_length=128)
    effort: str | None = Field(default=None, max_length=128)
    outcome_id: str | None = Field(default=None, max_length=128)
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
    project_id: str = Field(max_length=128)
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
    def __init__(self, runtime: GatewayDispatch):
        self.runtime = runtime
        self.store = runtime.dispatcher.store
        self.sessions = runtime.agent.sessions
        self.owner = LaunchOwner(principal="owner", installation=self.store.owner_store_id)

    def _roots(self, project: ProjectRecord) -> list[str]:
        return project.workspace_refs or [str(self.sessions.workspace)]

    async def _row(self, project: str, key: str) -> sqlite3.Row | None:
        return await self.store.run_read(
            lambda c: c.execute(
                "SELECT * FROM creation_previews WHERE project_id=? AND id=?", (project, key)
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

    async def _prepare(self, project: ProjectRecord, draft: _Draft) -> _Preview:
        root = Path(draft.workspace)
        checkout = None
        if draft.checkout_id and draft.kind == "session":
            checkout = await self._checkout(project, draft.checkout_id)
            if root != checkout.destination:
                raise LaunchHeldError("Checkout mismatch")
        elif str(root) not in self._roots(project):
            raise LaunchHeldError("Select an existing project folder")
        preview = _Preview(draft=draft, revision=project.revision, directory=_directory(root))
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
                project_id=project.id,
                outcome_id=draft.outcome_id,
                role=draft.role,
                title=draft.title,
                choice=choice,
                workspace=str(root),
                worktree_branch=checkout.branch if checkout else None,
                predecessor=draft.predecessor,
            )
        return preview

    async def _save(self, project: ProjectRecord, draft: _Draft) -> sqlite3.Row:
        row = await self._row(project.id, draft.operation_id)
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
                        project.id,
                        project.revision,
                        draft.kind,
                        preview.digest,
                        preview.model_dump_json(),
                        now,
                    ),
                )

            await self.store.run_write(save)
            row = await self._row(project.id, draft.operation_id)
        if not row or _Preview.model_validate_json(row["preview"]).draft != draft:
            raise OperationPayloadConflictError("Preview changed")
        return row

    @staticmethod
    def _claim(c: sqlite3.Connection, preview: _Preview) -> None:
        # Rejections before reservation must not leave phantom recovery cards.
        changed = c.execute(
            """UPDATE creation_previews SET state='pending'
               WHERE id=? AND digest=? AND state='preview' AND created_at>=?
               AND EXISTS (SELECT 1 FROM projects WHERE id=? AND revision=? AND NOT archived)""",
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

    async def _create_tree(self, preview: _Preview) -> None:
        tree = preview.tree
        assert tree
        inventory = await self.runtime.writers()
        active = set(self.runtime.agent.run_control.active_keys())
        writers = list(inventory.others)
        for assignment in await self.store.list_assignments(active_only=True):
            key = assignment.origin.session_key
            meta = self.sessions.read_saved_source_metadata(key)
            if key in active or meta is None or meta.has_execution_lease:
                writers.append(Writer(key, inventory.assignments.get(assignment.id), "assignment"))
        await asyncio.to_thread(
            create_worktree,
            tree,
            actor_id=self.owner.installation,
            confirmed_digest=tree.digest,
            writers=lambda: writers,
            claim_preview=lambda: self.store.run_write_sync(lambda c: self._claim(c, preview)),
        )

    async def _confirm(
        self, project: ProjectRecord, body: _Confirmation, recover: bool
    ) -> sqlite3.Row:
        row = await self._row(project.id, body.preview_id)
        if not row or body.digest != row["digest"]:
            raise OperationPayloadConflictError("Confirmation mismatch")
        preview = _Preview.model_validate_json(row["preview"])
        if preview.digest != body.digest or preview.revision != project.revision:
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
                if preview.draft.checkout_id:
                    await self._checkout(project, preview.draft.checkout_id)
                await self._launch(preview, recover)
            await self.store.run_write(lambda c: c.execute(
                """UPDATE creation_previews SET state='ready' WHERE id=? AND digest=?
                   AND state='pending'""", (body.preview_id, body.digest),
            ).rowcount)
            result = await self._row(project.id, body.preview_id)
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
               WHERE id=? AND project_id=? AND digest=? AND state='pending'""",
            (reason, row["id"], row["project_id"], row["digest"]),
        ).rowcount)

    async def _exit(self, action: str, body: _Confirmation) -> dict[str, Any]:
        row = await self._row(body.project_id, body.preview_id)
        if not row or row["digest"] != body.digest:
            raise OperationPayloadConflictError("Confirmation mismatch")
        preview = _Preview.model_validate_json(row["preview"])
        if preview.digest != body.digest or preview.draft.project_id != body.project_id:
            raise OperationPayloadConflictError("Preview identity changed")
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
               LEFT JOIN creation_previews p ON p.id=l.request_id AND p.project_id=l.project_id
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
                       WHERE id=? AND project_id=? AND kind='session' AND state='pending'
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
            workspace=p.draft.workspace,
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
                outcome_id=r.outcome_id,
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
               AND l.principal='owner' WHERE p.project_id=? AND
               (p.state IN ('pending','failed') OR (p.state='ready' AND p.kind='worktree'
               AND p.project_revision=?)) ORDER BY p.created_at DESC""",
                (self.owner.installation, project_id, project.revision),
            ).fetchall()
        )
        return dict(
            roots=[] if project.archived else self._roots(project),
            presets=[] if project.archived else sorted({"default", *self.runtime.config.model_presets}),
            items=[
                dict(self._view(r), allocation=r["allocation"], session_key=r["session_key"])
                for r in rows
            ],
        )

    async def execute(self, action: str, payload: dict[str, Any]) -> dict[str, Any]:
        if action not in {
            "projects.creation.preview",
            "projects.creation.confirm",
            "projects.creation.reconcile",
            "projects.launch.abandon",
            "projects.worktree.discard",
        }:
            raise ValueError("Unknown creation action")
        draft = _Draft.model_validate(payload) if action == "projects.creation.preview" else None
        body = draft or _Confirmation.model_validate(payload)
        if action in {"projects.launch.abandon", "projects.worktree.discard"}:
            assert isinstance(body, _Confirmation)
            try:
                return await self._exit(action, body)
            finally:
                self.runtime.invalidator.notify_work_changed(project_id=body.project_id)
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
        return dict(self._view(row), operation_id=body.operation_id)
