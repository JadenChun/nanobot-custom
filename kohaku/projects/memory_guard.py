"""Project-scoped memory, Dream, search, and prompt-context isolation guard."""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, cast

from loguru import logger

from kohaku.agent.tools.context import current_request_context
from kohaku.projects.context_provider import is_home_assistant_context
from kohaku.projects.models import SourceOriginLike, utc_now
from kohaku.projects.store import (
    MemoryExclusionMarkersError,
    WorkStore,
    WorkStoreError,
    read_memory_exclusion_markers,
)
from kohaku.projects.store_identity import OrphanMemoryExclusions

MemoryExclusionReason = Literal["project_linked", "home_session", "manual_exclusion"]
_VALID_EXCLUSION_REASONS = frozenset({"project_linked", "home_session", "manual_exclusion"})
_FORBIDDEN_CACHED_SECTION_IDS = frozenset(
    {
        "project_context",
        "project_decisions",
        "project_work",
        "superagent_work",
        "work_context",
    }
)
_FORBIDDEN_CACHED_SECTION_PREFIXES = ("project:", "work:", "superagent:")


def _new_exclusion_id() -> str:
    return f"excl_{uuid.uuid4().hex}"


class ProjectMemoryGuard:
    """Eligibility guard backed by ``WorkStore`` assignments and exclusions.

    When the store is missing or unreadable, the guard falls back to the marker
    file that every work-store write updates before it commits. Sessions named
    there stay excluded; ordinary chats that were never linked keep global
    memory. Only an untrustworthy marker file fails closed for every session.
    """

    def __init__(
        self,
        work_store: WorkStore | None,
        *,
        store_identity: str | None = None,
        home_session_key_provider: Callable[[], str | None] | None = None,
        markers_path: Path | None = None,
        orphan_exclusions: OrphanMemoryExclusions | None = None,
    ) -> None:
        self._work_store = work_store
        self._orphan_exclusions = orphan_exclusions
        self._store_identity = store_identity
        self._home_session_key_provider = home_session_key_provider
        self._markers_path = (
            markers_path
            if markers_path is not None
            else (work_store.memory_markers_path if work_store is not None else None)
        )

    def _marker_eligible(self, session_key: str) -> bool:
        """Decide eligibility without the database, using the marker file."""
        if self._markers_path is None:
            return False
        try:
            markers = read_memory_exclusion_markers(self._markers_path)
        except MemoryExclusionMarkersError as exc:
            logger.warning("Memory exclusion markers unusable; failing closed: {}", exc)
            return False
        if markers is None:
            # No marker file: eligible only if no work store was ever created
            # here. A store from before markers existed cannot be verified.
            return not (self._markers_path.parent / "work.db").exists()
        return session_key not in markers

    def _is_home_session(self, session_key: str) -> tuple[bool, bool]:
        """Return ``(is_home, check_failed)`` so provider errors fail closed."""
        if self._home_session_key_provider is None:
            return False, False
        try:
            home_key = self._home_session_key_provider()
        except Exception as exc:
            logger.warning("Home session lookup failed; failing closed: {}", exc)
            return False, True
        return (
            isinstance(home_key, str) and bool(home_key.strip()) and home_key == session_key,
            False,
        )

    def home_search_projects(self) -> dict[str, tuple[str, str, int, str]]:
        """Return current source identities and labels for a Home search only."""
        ctx = current_request_context()
        if (not self._work_store or not ctx or not ctx.source_state or not ctx.session_key
                or ctx.channel != "websocket" or not self._is_home_session(ctx.session_key)[0]
                or not is_home_assistant_context(ctx, home_session_key=ctx.session_key)):
            return {}
        identity = ctx.source_state.store_identity
        if self._store_identity and identity != self._store_identity:
            return {}

        def read(c: sqlite3.Connection) -> dict[str, tuple[str, str, int, str]]:
            return {
                key: (identity, incarnation, generation, name)
                for key, incarnation, generation, name in c.execute(
                    """SELECT a.session_key, a.incarnation, a.generation, p.name
                       FROM assignments a JOIN projects p ON p.id=a.project_id
                       WHERE a.store_identity=? AND a.active=1 AND NOT EXISTS (
                         SELECT 1 FROM memory_exclusions x WHERE x.store_identity=a.store_identity
                         AND x.session_key=a.session_key AND x.reason!='project_linked'
                         AND (x.incarnation IS NULL OR x.incarnation=a.incarnation)
                         AND (x.generation IS NULL OR x.generation=a.generation))""", (identity,),
                ) if not self._orphan_exclusions or self._orphan_exclusions.is_session_memory_eligible(key)
            }

        try:
            return self._work_store.run_read_sync(read)
        except (WorkStoreError, OSError, sqlite3.Error):
            return {}

    def is_session_memory_eligible(
        self,
        session_key: str,
        *,
        incarnation: str | None = None,
        generation: int | None = None,
        store_identity: str | None = None,
    ) -> bool:
        """Return whether ``session_key`` may enter rollout extraction, Dream, or search.

        Excludes any session with an active or historical (``active = 0``) assignment
        to a Project, or a matching row in ``memory_exclusions``. When the store is missing or
        raises, decides from the marker file instead.

        The Kohaku Home conversation is not excluded just for being Home: like an
        ordinary chat it feeds shared memory, so the owner can ask it to remember
        things. Project-linked worker sessions stay excluded.
        """
        if not isinstance(cast(object, session_key), str) or not session_key.strip():
            return False
        from kohaku.webui.home_history import is_archived

        if is_archived(session_key):
            return False
        if isinstance(generation, bool) or (generation is not None and generation < 0):
            return False
        if (self._orphan_exclusions is not None
                and not self._orphan_exclusions.is_session_memory_eligible(session_key)):
            return False
        if self._work_store is None:
            return self._marker_eligible(session_key)

        def _check(conn: sqlite3.Connection) -> bool:
            if store_identity is not None:
                asg_row = conn.execute(
                    """
                    SELECT 1 FROM assignments
                    WHERE store_identity = ? AND session_key = ? AND project_id IS NOT NULL
                    LIMIT 1
                    """,
                    (store_identity, session_key),
                ).fetchone()
            else:
                asg_row = conn.execute(
                    "SELECT 1 FROM assignments WHERE session_key = ? AND project_id IS NOT NULL LIMIT 1",
                    (session_key,),
                ).fetchone()
            if asg_row is not None:
                return False

            if store_identity is not None:
                excl_row = conn.execute(
                    """
                    SELECT 1 FROM memory_exclusions
                    WHERE store_identity = ?
                      AND session_key = ?
                      AND (incarnation IS NULL OR ? IS NULL OR incarnation = ?)
                      AND (generation IS NULL OR ? IS NULL OR generation = ?)
                    LIMIT 1
                    """,
                    (
                        store_identity,
                        session_key,
                        incarnation,
                        incarnation,
                        generation,
                        generation,
                    ),
                ).fetchone()
            else:
                excl_row = conn.execute(
                    """
                    SELECT 1 FROM memory_exclusions
                    WHERE session_key = ?
                      AND (incarnation IS NULL OR ? IS NULL OR incarnation = ?)
                      AND (generation IS NULL OR ? IS NULL OR generation = ?)
                    LIMIT 1
                    """,
                    (
                        session_key,
                        incarnation,
                        incarnation,
                        generation,
                        generation,
                    ),
                ).fetchone()
            return excl_row is None

        try:
            return self._work_store.run_read_sync(_check)
        except Exception as exc:
            logger.warning(
                "WorkStore memory eligibility check failed for {}; using markers: {}",
                session_key,
                exc,
            )
            return self._marker_eligible(session_key)

    def is_prompt_context_eligible(
        self,
        session_key: str,
        *,
        project_id: str | None = None,
        incarnation: str | None = None,
        generation: int | None = None,
        store_identity: str | None = None,
        section_ids: Sequence[str] | None = None,
        is_cached_template: bool = True,
    ) -> bool:
        """Verify cached prompt templates cannot carry cross-project context."""
        if not isinstance(cast(object, session_key), str) or not session_key.strip():
            return False
        if isinstance(generation, bool) or (generation is not None and generation < 0):
            return False
        if self._work_store is None:
            return False

        if is_cached_template and section_ids is not None:
            for section_id in section_ids:
                normalized = section_id.strip().lower()
                if (
                    normalized in _FORBIDDEN_CACHED_SECTION_IDS
                    or normalized.startswith(_FORBIDDEN_CACHED_SECTION_PREFIXES)
                ):
                    return False

        is_home, home_check_failed = self._is_home_session(session_key)
        if home_check_failed:
            return False
        if is_home and project_id is not None:
            return False

        def _check_prompt(conn: sqlite3.Connection) -> bool:
            if store_identity is not None:
                asg_rows = conn.execute(
                    """
                    SELECT project_id, incarnation, generation, active
                    FROM assignments
                    WHERE store_identity = ? AND session_key = ?
                    """,
                    (store_identity, session_key),
                ).fetchall()
            else:
                asg_rows = conn.execute(
                    """
                    SELECT project_id, incarnation, generation, active
                    FROM assignments
                    WHERE session_key = ?
                    """,
                    (session_key,),
                ).fetchall()

            for row in asg_rows:
                if row["project_id"] is None:
                    # A chat without a Project carries no Project's context.
                    if project_id is not None:
                        return False
                    continue
                if project_id is None or str(row["project_id"]) != project_id:
                    return False
                if int(row["active"]) == 1:
                    if incarnation is not None and str(row["incarnation"]) != incarnation:
                        return False
                    if generation is not None and int(row["generation"]) != generation:
                        return False

            if store_identity is not None:
                excl_rows = conn.execute(
                    """
                    SELECT reason, project_id FROM memory_exclusions
                    WHERE store_identity = ?
                      AND session_key = ?
                      AND (incarnation IS NULL OR ? IS NULL OR incarnation = ?)
                      AND (generation IS NULL OR ? IS NULL OR generation = ?)
                    """,
                    (
                        store_identity,
                        session_key,
                        incarnation,
                        incarnation,
                        generation,
                        generation,
                    ),
                ).fetchall()
            else:
                excl_rows = conn.execute(
                    """
                    SELECT reason, project_id FROM memory_exclusions
                    WHERE session_key = ?
                      AND (incarnation IS NULL OR ? IS NULL OR incarnation = ?)
                      AND (generation IS NULL OR ? IS NULL OR generation = ?)
                    """,
                    (
                        session_key,
                        incarnation,
                        incarnation,
                        generation,
                        generation,
                    ),
                ).fetchall()

            for row in excl_rows:
                reason = str(row["reason"])
                excl_project = str(row["project_id"]) if row["project_id"] is not None else None
                if reason == "home_session" and project_id is not None:
                    return False
                if excl_project is not None and (project_id is None or excl_project != project_id):
                    return False
                if reason == "manual_exclusion" and project_id is None:
                    return False

            return True

        try:
            return self._work_store.run_read_sync(_check_prompt)
        except (WorkStoreError, sqlite3.Error, OSError, ValueError) as exc:
            logger.warning("Prompt eligibility check failed closed for {}: {}", session_key, exc)
            return False
        except Exception as exc:
            logger.warning("Unexpected prompt eligibility error for {}: {}", session_key, exc)
            return False

    async def mark_session_excluded(
        self,
        *,
        session_key: str | None = None,
        origin: SourceOriginLike | None = None,
        store_identity: str | None = None,
        incarnation: str | None = None,
        generation: int | None = None,
        reason: MemoryExclusionReason = "manual_exclusion",
        project_id: str | None = None,
    ) -> str:
        """Persist an explicit exclusion row in ``memory_exclusions`` (idempotent)."""
        if self._work_store is None:
            raise WorkStoreError("WorkStore is unavailable")
        if reason not in _VALID_EXCLUSION_REASONS:
            raise ValueError(f"Unsupported memory exclusion reason: {reason!r}")

        if origin is not None:
            resolved_store = origin.store_identity
            resolved_key = origin.session_key
            resolved_inc = origin.incarnation if incarnation is None else incarnation
            resolved_gen = origin.generation if generation is None else generation
        else:
            if not session_key or not session_key.strip():
                raise ValueError("session_key must be a non-empty string")
            resolved_key = session_key
            resolved_store = (
                store_identity
                if store_identity is not None
                else (self._store_identity or self._work_store.owner_store_id)
            )
            resolved_inc = incarnation
            resolved_gen = generation

        if not resolved_store.strip():
            raise ValueError("store_identity must be a non-empty string")
        if resolved_inc is not None and not resolved_inc.strip():
            raise ValueError("incarnation cannot be blank when provided")
        if resolved_gen is not None and (isinstance(resolved_gen, bool) or resolved_gen < 0):
            raise ValueError("generation must be a non-negative integer")
        if project_id is not None and not project_id.strip():
            raise ValueError("project_id cannot be blank when provided")

        now_iso = utc_now().isoformat()

        def _insert(conn: sqlite3.Connection) -> str:
            existing = conn.execute(
                """
                SELECT id FROM memory_exclusions
                WHERE store_identity = ?
                  AND session_key = ?
                  AND COALESCE(incarnation, '') = COALESCE(?, '')
                  AND COALESCE(generation, -1) = COALESCE(?, -1)
                  AND reason = ?
                LIMIT 1
                """,
                (resolved_store, resolved_key, resolved_inc, resolved_gen, reason),
            ).fetchone()
            if existing is not None:
                return str(existing["id"])
            excl_id = _new_exclusion_id()
            conn.execute(
                """
                INSERT INTO memory_exclusions (
                    id, store_identity, session_key, incarnation, generation,
                    reason, project_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    excl_id,
                    resolved_store,
                    resolved_key,
                    resolved_inc,
                    resolved_gen,
                    reason,
                    project_id,
                    now_iso,
                ),
            )
            return excl_id

        return await self._work_store.run_write(_insert)


__all__ = [
    "MemoryExclusionReason",
    "ProjectMemoryGuard",
]
