"""Personal records. Each reminder row is one occurrence of a schedule."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from loguru import logger

from kohaku.cron.schedule import ScheduleError, next_fire

Record = dict[str, Any]


def now_ms() -> int:
    return int(time.time() * 1000)


def field(data: Record, name: str, size: int = 256) -> str:
    value = data.get(name)
    if not isinstance(value, str) or len(value) > size or "\x00" in value:
        raise ValueError(f"Invalid {name}")
    return value


def schedule(data: Record, default_zone: str, now: int) -> tuple[Record, int]:
    zone = data.get("tz") or default_zone
    try:
        tz = ZoneInfo(zone)
    except (ZoneInfoNotFoundError, TypeError) as exc:
        raise ValueError("Invalid time zone") from exc
    if sum(k in data for k in ("at", "every_seconds", "cron_expr", "in_seconds")) != 1:
        raise ValueError("Specify one schedule")
    spec: Record = {"tz": zone, "anchor": now}
    if "at" in data:
        dt = datetime.fromisoformat(field(data, "at"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=tz)
            if dt.utcoffset() != dt.replace(fold=1).utcoffset():
                raise ValueError("Specify a valid time with a UTC offset")
        spec.update(kind="at", atMs=int(dt.timestamp() * 1000))
    elif "cron_expr" in data:
        expr = field(data, "cron_expr", 100)
        if len(expr.split()) != 5:
            raise ValueError("Use a five-field cron expression")
        spec.update(kind="cron", expr=expr)
    else:
        recurring = "every_seconds" in data
        seconds = data.get("every_seconds" if recurring else "in_seconds")
        if type(seconds) is not int or not (60 if recurring else 1) <= seconds <= 315360000:
            raise ValueError("Invalid interval")
        if recurring:
            spec.update(kind="every", everyMs=seconds * 1000)
        else:
            spec.update(kind="at", atMs=now + seconds * 1000)
    try:
        due = next_fire(spec, now, now)
    except ScheduleError as exc:
        raise ValueError("Invalid schedule") from exc
    if due is None:
        raise ValueError("Choose a future time")
    return spec, due


def occurrence(
    series: str, spec: Record, due: int, text: str, source: Record | None, note: str | None
) -> Record:
    return dict(
        id=f"{series}-{due}",
        series=series,
        revision=1,
        schedule=spec,
        original=due,
        due=due,
        text=text,
        source=source,
        note_id=note,
        state="active",
        advanced=False,
        generation=0,
        fired=None,
        delivered=False,
    )


class Board:
    def __init__(self, path: Path, timezone: str):
        self.invalidate: Callable[[str, str, int], Awaitable[None]] | None = None
        self.path = path
        self.timezone = timezone
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db:
            if db.execute("PRAGMA user_version").fetchone()[0] > 1:
                raise ValueError("Unsupported Board version")
            db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS records(id TEXT PRIMARY KEY, kind TEXT, data TEXT);
                CREATE TABLE IF NOT EXISTS receipts(id TEXT PRIMARY KEY, digest TEXT, result TEXT);
                PRAGMA user_version=1;
                COMMIT;
            """)
        path.chmod(0o600)

    @staticmethod
    def _save(db: sqlite3.Connection, kind: str, row: Record) -> None:
        db.execute(
            "INSERT OR REPLACE INTO records VALUES(?,?,?)", (row["id"], kind, json.dumps(row))
        )

    def read(self, kind: str) -> list[Record]:
        with closing(sqlite3.connect(self.path)) as db:
            rows: list[Record] = [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT data FROM records WHERE kind=?",
                    ("note" if kind == "notes" else "reminder",),
                )
            ]
        if kind == "notes":
            return sorted(rows, key=lambda r: (r["pinned"], r["updated"]), reverse=True)
        if kind == "history":
            return sorted([r for r in rows if r["state"] != "active"], key=lambda r: -r["due"])
        if kind == "notices":
            return sorted([r for r in rows if r["fired"]], key=lambda r: -r["fired"])
        if kind not in ("alarms", "reminders"):
            raise ValueError("Unknown list")
        active = sorted([r for r in rows if r["state"] == "active"], key=lambda r: r["due"])
        if kind != "alarms":
            return active
        now = now_ms()
        alarms: list[Record] = []
        for item in active:
            spec = item["schedule"]
            if item["due"] > now:
                alarms.append(item)
            if item["advanced"] or spec["kind"] == "at":
                continue
            cursor = max(now, item["original"])
            for _ in range(8):
                due = next_fire(spec, spec["anchor"], cursor)
                if due is None or due > now + 604800000:
                    break
                alarms.append(occurrence(item["series"], spec, due, item["text"], None, None))
                cursor = due
        return [
            dict(id=r["id"], text=r["text"], due=r["due"], generation=r["generation"])
            for r in sorted(alarms, key=lambda r: r["due"])[:48]
        ]

    async def changed(self, kind: str, row: Record) -> None:
        if self.invalidate:
            try:
                await self.invalidate(kind, row["id"], row["revision"])
            except Exception:
                logger.warning("Board refresh failed")

    def mutate(self, action: str, payload: Record, source: Record | None = None) -> Record:
        op = field(payload, "operation_id")
        if not op.strip():
            raise ValueError("Missing operation ID")
        digest = hashlib.sha256(
            json.dumps([action, payload, source], sort_keys=True).encode()
        ).hexdigest()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT digest,result FROM receipts WHERE id=?", (op,)).fetchone()
            if previous:
                if digest != previous[0]:
                    raise ValueError("Operation conflict")
                return json.loads(previous[1])
            row = self._change(db, action, payload, source)
            db.execute("INSERT INTO receipts VALUES (?,?,?)", (op, digest, json.dumps(row)))
            return row

    def _change(
        self, db: sqlite3.Connection, action: str, p: Record, source: Record | None
    ) -> Record:
        kind, verb = action.split(".", 1)
        now = now_ms()
        row: Record = {}
        if verb != "create":
            found = db.execute(
                "SELECT data FROM records WHERE kind=? AND id=?", (kind, field(p, "id"))
            ).fetchone()
            if not found:
                raise ValueError("Record unavailable")
            row = json.loads(found[0])
            if type(p.get("revision")) is not int or row["revision"] != p["revision"]:
                raise ValueError("Revision conflict")
            row["revision"] += 1
        if kind == "note" and verb in ("create", "update", "pin"):
            if not row:
                row = dict(id=uuid.uuid4().hex, revision=1, title="", body="", pinned=False)
            for key, size in (("body", 16000), ("title", 200)):
                if key in p:
                    row[key] = field(p, key, size)
            if "pinned" in p:
                if type(p["pinned"]) is not bool:
                    raise ValueError("Invalid pin")
                row["pinned"] = p["pinned"]
            if not (row["title"] + row["body"]).strip():
                raise ValueError("Write a note first")
            row["updated"] = now
        elif kind == "reminder":
            if row and row["state"] != "active":
                raise ValueError("Reminder is closed")
            if verb == "create":
                spec, due = schedule(p, self.timezone, now)
                text = field(p, "text", 500).strip()
                if not text:
                    raise ValueError("Missing reminder text")
                note = field(p, "note_id") if p.get("note_id") else None
                if (
                    note
                    and not db.execute(
                        "SELECT 1 FROM records WHERE kind='note' AND id=?", (note,)
                    ).fetchone()
                ):
                    raise ValueError("Note unavailable")
                row = occurrence(uuid.uuid4().hex, spec, due, text, source, note)
            elif verb in ("cancel", "reschedule"):
                for (value,) in db.execute(
                    "SELECT data FROM records WHERE kind='reminder' AND json_extract(data,'$.series')=?",
                    (row["series"],),
                ).fetchall():
                    other: Record = json.loads(value)
                    if other["state"] == "active":
                        other.update(state="cancelled", revision=other["revision"] + 1)
                        self._save(db, kind, other)
                row["state"] = "cancelled"
                if verb == "reschedule":
                    spec, due = schedule(p, self.timezone, now)
                    row = occurrence(
                        uuid.uuid4().hex, spec, due, row["text"], row["source"], row["note_id"]
                    )
            elif verb in ("complete", "snooze"):
                self._advance(db, row)
                if verb == "complete":
                    row["state"] = "done"
                else:
                    _, due = schedule(p, self.timezone, now)
                    row.update(due=due, delivered=False, generation=row["generation"] + 1, retry=0)
            else:
                raise ValueError("Unknown reminder action")
        else:
            raise ValueError("Unknown action")
        self._save(db, kind, row)
        return row

    def _advance(self, db: sqlite3.Connection, row: Record) -> None:
        if row["advanced"]:
            return
        spec = row["schedule"]
        due = next_fire(spec, spec["anchor"], row["original"])
        if due is not None:
            child = occurrence(row["series"], spec, due, row["text"], row["source"], row["note_id"])
            self._save(db, "reminder", child)
        row["advanced"] = True

    def claim(self) -> list[Record]:
        now = now_ms()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            batch: list[Record] = []
            for (value,) in db.execute(
                """SELECT data FROM records WHERE kind='reminder'
                AND json_extract(data,'$.state')='active' AND json_extract(data,'$.due')<=?
                AND json_extract(data,'$.delivered')=0 AND coalesce(json_extract(data,'$.retry'),0)<=?
                LIMIT 32""",
                (now, now),
            ).fetchall():
                row: Record = json.loads(value)
                self._advance(db, row)
                row.update(fired=row["fired"] or now, retry=now + 300000)
                self._save(db, "reminder", row)
                batch.append(row)
            return batch

    def finish(self, batch: list[Record]) -> None:
        with closing(sqlite3.connect(self.path)) as db, db:
            for r in batch:
                db.execute(
                    """UPDATE records SET data=json_set(data,'$.delivered',json('true'))
                    WHERE id=? AND json_extract(data,'$.revision')=?""",
                    (r["id"], r["revision"]),
                )

    async def run(self, notify: Callable[[str, str], Awaitable[bool]]) -> None:
        while True:
            try:
                batch = await asyncio.to_thread(self.claim)
                if batch:
                    await self.changed("reminder", batch[0])
                    active = {
                        r["id"]: r["revision"]
                        for r in await asyncio.to_thread(self.read, "reminders")
                    }
                    batch = [r for r in batch if active.get(r["id"]) == r["revision"]]
                    if batch:
                        text = (
                            batch[0]["text"]
                            if len(batch) == 1
                            else f"{len(batch)} reminders are due. Open Board."
                        )
                        if await notify(text, batch[0]["id"]):
                            await asyncio.to_thread(self.finish, batch)
            except Exception:
                logger.exception("Board could not deliver reminders")
            await asyncio.sleep(3)
