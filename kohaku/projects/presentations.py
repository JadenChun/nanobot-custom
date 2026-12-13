"""Delivered presentation card binding and ordinal reference resolution (Schema V3)."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from kohaku.projects.models import SourceOrigin, SourceOriginLike, utc_now
from kohaku.projects.store import SchemaMigrationError, WorkStore

PresentationItemType = Literal[
    "project",
    "outcome",
    "assignment",
    "question",
    "decision",
    "proposal",
]
PresentationResolutionStatus = Literal[
    "resolved",
    "expired",
    "ambiguous",
    "not_found",
    "origin_mismatch",
    "prose_clarify",
    "invalid_reference",
]

_ORDINAL_WORDS: dict[str, int] = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}

_ORDINAL_SUFFIX_NOUNS = r"(?:one|item|option|choice|project|outcome|assignment|question|decision|proposal|card|entry)"
_WORD_ORDINAL_RE = re.compile(
    rf"^(?:the\s+)?({'|'.join(_ORDINAL_WORDS)})(?:\s+{_ORDINAL_SUFFIX_NOUNS})?$"
)
_DIGIT_ORDINAL_RE = re.compile(
    rf"^(?:the\s+)?(?:(?:number|no\.?|item|option|choice|card)\s+|#)?(\d+)(?:st|nd|rd|th)?(?:\s+{_ORDINAL_SUFFIX_NOUNS})?$"
)
_LAST_ORDINAL_RE = re.compile(
    rf"^(?:the\s+)?(?:last|final)(?:\s+{_ORDINAL_SUFFIX_NOUNS})?$"
)


def _normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _require_non_empty(value: str, *, field_name: str) -> str:
    if not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


class PresentationItem(BaseModel):
    """One ordered item rendered inside a delivered structured presentation card."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ordinal: int
    item_type: PresentationItemType
    item_id: str
    project_id: str | None = None
    revision: int = 1
    label: str

    @field_validator("ordinal")
    @classmethod
    def _validate_ordinal(cls, value: int) -> int:
        if isinstance(value, bool) or value < 1:
            raise ValueError("ordinal must be a positive integer")
        return value

    @field_validator("revision")
    @classmethod
    def _validate_revision(cls, value: int) -> int:
        if isinstance(value, bool) or value < 1:
            raise ValueError("revision must be a positive integer")
        return value

    @field_validator("item_id", "label")
    @classmethod
    def _validate_strings(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", None) or "field"
        return _require_non_empty(value, field_name=str(field_name))

    @field_validator("project_id")
    @classmethod
    def _validate_optional_project_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _require_non_empty(value, field_name="project_id")


_ITEMS_LIST_ADAPTER = TypeAdapter(list[PresentationItem])


class DeliveredPresentation(BaseModel):
    """One structured card delivered to a specific conversation origin and audience."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    origin: SourceOrigin
    message_id: str
    audience: str
    card_kind: str
    items: list[PresentationItem]
    expires_at: datetime | None = None
    created_at: datetime

    @field_validator("id", "message_id", "audience", "card_kind")
    @classmethod
    def _validate_required_strings(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", None) or "field"
        return _require_non_empty(value, field_name=str(field_name))

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @field_validator("expires_at")
    @classmethod
    def _validate_expires_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return _normalize_utc(value)

    def is_expired(self, *, now: datetime | None = None) -> bool:
        if self.expires_at is None:
            return False
        current = _normalize_utc(now) if now is not None else utc_now()
        return current >= self.expires_at


class PresentationResolutionResult(BaseModel):
    """Structured result of resolving a user reference against delivered cards."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: PresentationResolutionStatus
    needs_clarification: bool
    presentation: DeliveredPresentation | None = None
    item: PresentationItem | None = None
    candidates: list[PresentationItem] = Field(default_factory=list)
    message: str


def _col_str(row: sqlite3.Row, key: str) -> str:
    value: object = row[key]
    if not isinstance(value, str):
        raise SchemaMigrationError(f"Expected string column {key!r}")
    return value


def _col_opt_str(row: sqlite3.Row, key: str) -> str | None:
    value: object = row[key]
    if value is None:
        return None
    if not isinstance(value, str):
        raise SchemaMigrationError(f"Expected nullable string column {key!r}")
    return value


def _col_int(row: sqlite3.Row, key: str) -> int:
    value: object = row[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaMigrationError(f"Expected integer column {key!r}")
    return value


def _row_to_presentation(row: sqlite3.Row) -> DeliveredPresentation:
    items = _ITEMS_LIST_ADAPTER.validate_json(_col_str(row, "items_json"))
    items_sorted = sorted(items, key=lambda item: item.ordinal)
    expires_raw = _col_opt_str(row, "expires_at")
    return DeliveredPresentation(
        id=_col_str(row, "id"),
        origin=SourceOrigin(
            store_identity=_col_str(row, "store_identity"),
            session_key=_col_str(row, "session_key"),
            incarnation=_col_str(row, "incarnation"),
            generation=_col_int(row, "generation"),
        ),
        message_id=_col_str(row, "message_id"),
        audience=_col_str(row, "audience"),
        card_kind=_col_str(row, "card_kind"),
        items=items_sorted,
        expires_at=datetime.fromisoformat(expires_raw) if expires_raw is not None else None,
        created_at=datetime.fromisoformat(_col_str(row, "created_at")),
    )


def parse_ordinal_reference(reference: str, *, item_count: int) -> int | None:
    """Parse an unambiguous ordinal reference (1-based), or ``None`` for non-ordinals."""
    normalized = " ".join(reference.strip().lower().split())
    if not normalized:
        return None
    normalized = re.sub(r"[.!?,:;]+$", "", normalized).strip()
    if not normalized:
        return None

    word_match = _WORD_ORDINAL_RE.fullmatch(normalized)
    if word_match is not None:
        return _ORDINAL_WORDS[word_match.group(1)]

    digit_match = _DIGIT_ORDINAL_RE.fullmatch(normalized)
    if digit_match is not None:
        return int(digit_match.group(1))

    if _LAST_ORDINAL_RE.fullmatch(normalized) is not None and item_count > 0:
        return item_count

    return None


class PresentationStore:
    """Origin- and audience-bound persistence for ``delivered_presentations``."""

    def __init__(
        self,
        store: WorkStore,
        *,
        now_fn: Callable[[], datetime] = utc_now,
    ) -> None:
        self._store = store
        self._now_fn = now_fn

    async def record_presentation(
        self,
        *,
        origin: SourceOriginLike,
        message_id: str,
        audience: str,
        card_kind: str,
        items: Sequence[PresentationItem | Mapping[str, Any]],
        presentation_id: str | None = None,
        expires_at: datetime | None = None,
        ttl_seconds: float | None = None,
    ) -> DeliveredPresentation:
        """Persist one delivered presentation card in ``delivered_presentations``."""
        validated_origin = SourceOrigin.from_origin(origin)
        clean_message_id = _require_non_empty(message_id, field_name="message_id").strip()
        clean_audience = _require_non_empty(audience, field_name="audience").strip()
        clean_card_kind = _require_non_empty(card_kind, field_name="card_kind").strip()

        normalized_items: list[PresentationItem] = []
        seen_ordinals: set[int] = set()
        for idx, raw_item in enumerate(items, start=1):
            if isinstance(raw_item, PresentationItem):
                item = raw_item
            else:
                item_dict = dict(raw_item)
                item_dict.setdefault("ordinal", idx)
                item = PresentationItem.model_validate(item_dict)
            if item.ordinal in seen_ordinals:
                raise ValueError(f"Duplicate presentation item ordinal: {item.ordinal}")
            seen_ordinals.add(item.ordinal)
            normalized_items.append(item)
        normalized_items.sort(key=lambda item: item.ordinal)

        created_at = _normalize_utc(self._now_fn())
        resolved_expires_at: datetime | None = None
        if expires_at is not None:
            resolved_expires_at = _normalize_utc(expires_at)
        elif ttl_seconds is not None:
            if isinstance(ttl_seconds, bool) or ttl_seconds <= 0:
                raise ValueError("ttl_seconds must be positive")
            resolved_expires_at = created_at + timedelta(seconds=float(ttl_seconds))

        pres = DeliveredPresentation(
            id=(presentation_id or f"pres_{uuid.uuid4().hex}").strip(),
            origin=validated_origin,
            message_id=clean_message_id,
            audience=clean_audience,
            card_kind=clean_card_kind,
            items=normalized_items,
            expires_at=resolved_expires_at,
            created_at=created_at,
        )
        items_json = json.dumps(
            [item.model_dump(mode="json") for item in pres.items],
            separators=(",", ":"),
            ensure_ascii=False,
        )

        def _write(conn: sqlite3.Connection) -> None:
            conn.execute(
                """
                INSERT INTO delivered_presentations (
                    id, store_identity, session_key, incarnation, generation,
                    message_id, audience, card_kind, items_json, expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pres.id,
                    pres.origin.store_identity,
                    pres.origin.session_key,
                    pres.origin.incarnation,
                    pres.origin.generation,
                    pres.message_id,
                    pres.audience,
                    pres.card_kind,
                    items_json,
                    pres.expires_at.isoformat() if pres.expires_at is not None else None,
                    pres.created_at.isoformat(),
                ),
            )

        await self._store.run_write(_write)
        return pres

    async def get_presentation(
        self,
        presentation_id: str,
        *,
        origin: SourceOriginLike | None = None,
        audience: str | None = None,
    ) -> DeliveredPresentation | None:
        """Fetch one delivered card, optionally enforcing exact origin and audience."""
        expected_origin = SourceOrigin.from_origin(origin) if origin is not None else None

        def _read(conn: sqlite3.Connection) -> DeliveredPresentation | None:
            row = conn.execute(
                "SELECT * FROM delivered_presentations WHERE id = ?",
                (presentation_id,),
            ).fetchone()
            return _row_to_presentation(row) if row is not None else None

        pres = await self._store.run_read(_read)
        if pres is None:
            return None
        if expected_origin is not None and not pres.origin.same_origin(expected_origin):
            return None
        if audience is not None and pres.audience != audience:
            return None
        return pres

    async def list_presentations(
        self,
        *,
        origin: SourceOriginLike,
        audience: str,
        card_kind: str | None = None,
        include_expired: bool = False,
        limit: int = 20,
        now: datetime | None = None,
    ) -> list[DeliveredPresentation]:
        """List cards bound strictly to ``origin`` and ``audience``, newest first."""
        expected_origin = SourceOrigin.from_origin(origin)
        current_now = _normalize_utc(now) if now is not None else _normalize_utc(self._now_fn())
        bounded_limit = max(1, min(limit, 100))

        def _read(conn: sqlite3.Connection) -> list[DeliveredPresentation]:
            if card_kind is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM delivered_presentations
                    WHERE store_identity = ?
                      AND session_key = ?
                      AND incarnation = ?
                      AND generation = ?
                      AND audience = ?
                      AND card_kind = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (
                        expected_origin.store_identity,
                        expected_origin.session_key,
                        expected_origin.incarnation,
                        expected_origin.generation,
                        audience,
                        card_kind,
                        bounded_limit,
                    ),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM delivered_presentations
                    WHERE store_identity = ?
                      AND session_key = ?
                      AND incarnation = ?
                      AND generation = ?
                      AND audience = ?
                    ORDER BY created_at DESC, rowid DESC
                    LIMIT ?
                    """,
                    (
                        expected_origin.store_identity,
                        expected_origin.session_key,
                        expected_origin.incarnation,
                        expected_origin.generation,
                        audience,
                        bounded_limit,
                    ),
                ).fetchall()
            return [_row_to_presentation(row) for row in rows]

        cards = await self._store.run_read(_read)
        if include_expired:
            return cards
        return [card for card in cards if not card.is_expired(now=current_now)]

    async def resolve_reference(
        self,
        reference: str,
        *,
        origin: SourceOriginLike,
        audience: str,
        presentation_id: str | None = None,
        message_id: str | None = None,
        card_kind: str | None = None,
        now: datetime | None = None,
    ) -> PresentationResolutionResult:
        """Resolve an ordinal or ID reference strictly against original card bindings."""
        expected_origin = SourceOrigin.from_origin(origin)
        current_now = _normalize_utc(now) if now is not None else _normalize_utc(self._now_fn())
        clean_ref = reference.strip() if isinstance(cast(object, reference), str) else ""
        if not clean_ref:
            return PresentationResolutionResult(
                status="invalid_reference",
                needs_clarification=True,
                message="Reference must be a non-empty string.",
            )

        selected_card: DeliveredPresentation | None = None

        if presentation_id is not None:
            raw_card = await self.get_presentation(presentation_id)
            if raw_card is None:
                return PresentationResolutionResult(
                    status="not_found",
                    needs_clarification=True,
                    message=f"Presentation {presentation_id!r} was not found.",
                )
            if not raw_card.origin.same_origin(expected_origin) or raw_card.audience != audience:
                return PresentationResolutionResult(
                    status="origin_mismatch",
                    needs_clarification=True,
                    message="Presentation belongs to a different conversation origin or audience.",
                )
            if card_kind is not None and raw_card.card_kind != card_kind:
                return PresentationResolutionResult(
                    status="not_found",
                    needs_clarification=True,
                    message=f"Presentation {presentation_id!r} does not match card kind {card_kind!r}.",
                )
            selected_card = raw_card
        else:
            def _load_candidates(
                conn: sqlite3.Connection,
            ) -> tuple[list[DeliveredPresentation], bool]:
                if message_id is not None:
                    if card_kind is not None:
                        exact_rows = conn.execute(
                            """
                            SELECT * FROM delivered_presentations
                            WHERE store_identity = ?
                              AND session_key = ?
                              AND incarnation = ?
                              AND generation = ?
                              AND audience = ?
                              AND message_id = ?
                              AND card_kind = ?
                            ORDER BY created_at DESC, rowid DESC
                            """,
                            (
                                expected_origin.store_identity,
                                expected_origin.session_key,
                                expected_origin.incarnation,
                                expected_origin.generation,
                                audience,
                                message_id,
                                card_kind,
                            ),
                        ).fetchall()
                    else:
                        exact_rows = conn.execute(
                            """
                            SELECT * FROM delivered_presentations
                            WHERE store_identity = ?
                              AND session_key = ?
                              AND incarnation = ?
                              AND generation = ?
                              AND audience = ?
                              AND message_id = ?
                            ORDER BY created_at DESC, rowid DESC
                            """,
                            (
                                expected_origin.store_identity,
                                expected_origin.session_key,
                                expected_origin.incarnation,
                                expected_origin.generation,
                                audience,
                                message_id,
                            ),
                        ).fetchall()
                    other_exists = False
                    if not exact_rows:
                        other_row = conn.execute(
                            "SELECT 1 FROM delivered_presentations WHERE message_id = ? LIMIT 1",
                            (message_id,),
                        ).fetchone()
                        other_exists = other_row is not None
                    return [_row_to_presentation(row) for row in exact_rows], other_exists

                if card_kind is not None:
                    exact_rows = conn.execute(
                        """
                        SELECT * FROM delivered_presentations
                        WHERE store_identity = ?
                          AND session_key = ?
                          AND incarnation = ?
                          AND generation = ?
                          AND audience = ?
                          AND card_kind = ?
                        ORDER BY created_at DESC, rowid DESC
                        LIMIT 10
                        """,
                        (
                            expected_origin.store_identity,
                            expected_origin.session_key,
                            expected_origin.incarnation,
                            expected_origin.generation,
                            audience,
                            card_kind,
                        ),
                    ).fetchall()
                else:
                    exact_rows = conn.execute(
                        """
                        SELECT * FROM delivered_presentations
                        WHERE store_identity = ?
                          AND session_key = ?
                          AND incarnation = ?
                          AND generation = ?
                          AND audience = ?
                        ORDER BY created_at DESC, rowid DESC
                        LIMIT 10
                        """,
                        (
                            expected_origin.store_identity,
                            expected_origin.session_key,
                            expected_origin.incarnation,
                            expected_origin.generation,
                            audience,
                        ),
                    ).fetchall()
                other_exists = False
                if not exact_rows:
                    other_row = conn.execute(
                        """
                        SELECT 1 FROM delivered_presentations
                        WHERE session_key = ?
                        LIMIT 1
                        """,
                        (expected_origin.session_key,),
                    ).fetchone()
                    other_exists = other_row is not None
                return [_row_to_presentation(row) for row in exact_rows], other_exists

            candidates, foreign_exists = await self._store.run_read(_load_candidates)
            if not candidates:
                if foreign_exists:
                    return PresentationResolutionResult(
                        status="origin_mismatch",
                        needs_clarification=True,
                        message=(
                            "Available cards belong to a different session origin "
                            "or audience and cannot be referenced here."
                        ),
                    )
                return PresentationResolutionResult(
                    status="not_found",
                    needs_clarification=True,
                    message="No delivered presentation card was found for this conversation.",
                )

            latest = candidates[0]
            same_msg_cards = [card for card in candidates if card.message_id == latest.message_id]
            if len(same_msg_cards) > 1:
                if all(card.is_expired(now=current_now) for card in same_msg_cards):
                    return PresentationResolutionResult(
                        status="expired",
                        needs_clarification=True,
                        presentation=latest,
                        message="The referenced presentation cards have expired; please refresh.",
                    )
                return PresentationResolutionResult(
                    status="ambiguous",
                    needs_clarification=True,
                    message=(
                        "Multiple cards were delivered in the same message; "
                        "please clarify which card or item you mean."
                    ),
                )
            selected_card = latest

        assert selected_card is not None
        if selected_card.is_expired(now=current_now):
            return PresentationResolutionResult(
                status="expired",
                needs_clarification=True,
                presentation=selected_card,
                message=(
                    f"Presentation card {selected_card.id!r} has expired; "
                    "please revalidate current project state before acting."
                ),
            )

        if not selected_card.items:
            return PresentationResolutionResult(
                status="invalid_reference",
                needs_clarification=True,
                presentation=selected_card,
                message="Presentation card contains no selectable items.",
            )

        ordinal = parse_ordinal_reference(clean_ref, item_count=len(selected_card.items))
        if ordinal is not None:
            for item in selected_card.items:
                if item.ordinal == ordinal:
                    return PresentationResolutionResult(
                        status="resolved",
                        needs_clarification=False,
                        presentation=selected_card,
                        item=item,
                        message=f"Resolved ordinal #{ordinal} to {item.item_type} {item.item_id}.",
                    )
            return PresentationResolutionResult(
                status="invalid_reference",
                needs_clarification=True,
                presentation=selected_card,
                candidates=list(selected_card.items),
                message=(
                    f"Ordinal #{ordinal} is out of range for card {selected_card.id!r} "
                    f"({len(selected_card.items)} item(s))."
                ),
            )

        exact_id_matches = [item for item in selected_card.items if item.item_id == clean_ref]
        if len(exact_id_matches) == 1:
            matched = exact_id_matches[0]
            return PresentationResolutionResult(
                status="resolved",
                needs_clarification=False,
                presentation=selected_card,
                item=matched,
                message=f"Resolved exact ID {matched.item_id}.",
            )
        if len(exact_id_matches) > 1:
            return PresentationResolutionResult(
                status="ambiguous",
                needs_clarification=True,
                presentation=selected_card,
                candidates=exact_id_matches,
                message=f"Multiple items in card {selected_card.id!r} share ID {clean_ref!r}.",
            )

        folded = " ".join(clean_ref.lower().split())
        exact_label_matches = [
            item
            for item in selected_card.items
            if " ".join(item.label.lower().split()) == folded
        ]
        if len(exact_label_matches) == 1:
            matched = exact_label_matches[0]
            return PresentationResolutionResult(
                status="resolved",
                needs_clarification=False,
                presentation=selected_card,
                item=matched,
                message=f"Resolved exact label {matched.label!r}.",
            )
        if len(exact_label_matches) > 1:
            return PresentationResolutionResult(
                status="ambiguous",
                needs_clarification=True,
                presentation=selected_card,
                candidates=exact_label_matches,
                message=f"Multiple items match {clean_ref!r}; please clarify by number.",
            )

        partial_matches = [
            item
            for item in selected_card.items
            if folded and folded in " ".join(item.label.lower().split())
        ]
        if len(partial_matches) > 1:
            return PresentationResolutionResult(
                status="ambiguous",
                needs_clarification=True,
                presentation=selected_card,
                candidates=partial_matches,
                message=f"Reference {clean_ref!r} matches multiple items; please clarify.",
            )

        return PresentationResolutionResult(
            status="prose_clarify",
            needs_clarification=True,
            presentation=selected_card,
            candidates=partial_matches or list(selected_card.items),
            message=(
                f"Reference {clean_ref!r} is free-form prose rather than an exact ordinal "
                "or item ID; please clarify which item you mean."
            ),
        )


__all__ = [
    "DeliveredPresentation",
    "PresentationItem",
    "PresentationItemType",
    "PresentationResolutionResult",
    "PresentationResolutionStatus",
    "PresentationStore",
    "parse_ordinal_reference",
]
