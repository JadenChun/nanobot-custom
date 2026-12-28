"""Owner-only Android notifications. FCM transports opaque, expiring events."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import secrets
import sqlite3
import time
from contextlib import closing
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from loguru import logger

from kohaku.remote.store import RemoteAccessStore
from kohaku.webui.metadata import WEBUI_SYSTEM_COMMAND_TURN_PREFIX

TTL = 900


def notification_event(chat_id: str, payload: dict[str, Any]) -> dict[str, str] | None:
    event = payload.get("event")
    ref = payload.get("turn_id")
    if event == "turn_end":
        kind = payload.get("outcome", "completed")
        if kind not in ("completed", "failed"):
            return None
    elif event == "external_approval" and payload.get("approval") is not None:
        kind = "attention"
        ref = payload.get("approval_id")
    elif event == "recovery_state" and payload.get("status") in ("awaiting_user", "failed"):
        ref = payload.get("recovery_id") or ref
        kind = "attention" if payload["status"] == "awaiting_user" else "failed"
    else:
        return None
    if not isinstance(ref, str) or not ref or ref.startswith(WEBUI_SYSTEM_COMMAND_TURN_PREFIX):
        return None
    key = json.dumps([chat_id, ref, kind], separators=(",", ":"), ensure_ascii=False)
    return {"chatId": chat_id, "kind": kind, "id": hashlib.sha256(key.encode()).hexdigest()}


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _is_unregistered(response: httpx.Response) -> bool:
    if response.status_code != 404:
        return False
    try:
        body: object = response.json()
    except ValueError:
        return False
    if not isinstance(body, dict):
        return False
    error = cast(dict[object, object], body).get("error")
    if not isinstance(error, dict):
        return False
    details = cast(dict[object, object], error).get("details")
    if not isinstance(details, list):
        return False
    return any(
        isinstance(item, dict) and cast(dict[object, object], item).get("errorCode") == "UNREGISTERED"
        for item in cast(list[object], details)
    )


class AndroidPush:
    def __init__(self, root: Path, credentials: Any) -> None:
        self.store = RemoteAccessStore(root)
        self.credentials = credentials
        self.path = root / "notifications.sqlite3"
        self.wake = asyncio.Event()

    @classmethod
    def configured(cls, root: Path) -> AndroidPush | None:
        path = os.environ.get("KOHAKU_FCM_CREDENTIALS")
        if not path:
            return None
        try:
            service_account = import_module("google.oauth2.service_account")

            credentials = service_account.Credentials.from_service_account_file(
                path, scopes=["https://www.googleapis.com/auth/firebase.messaging"]
            )
            if not credentials.project_id:
                raise ValueError
            return cls(root, credentials)
        except Exception:
            logger.warning("Android push is unavailable. Check the push extra and FCM credentials.")
            return None

    def _open(self) -> sqlite3.Connection:
        self.store.ensure_root()
        if not self.path.exists():
            self.path.touch(mode=0o600, exist_ok=True)
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS devices (
                device TEXT PRIMARY KEY, pairing TEXT, token TEXT UNIQUE, public BLOB,
                secret BLOB, categories TEXT
            );
            CREATE TABLE IF NOT EXISTS queue (
                device TEXT REFERENCES devices ON DELETE CASCADE, id TEXT, chat TEXT,
                kind TEXT, created INTEGER, due REAL, attempts INTEGER DEFAULT 0,
                other INTEGER DEFAULT 0,
                PRIMARY KEY(device,id)
            );
        """)
        return db

    def _owners(self) -> dict[str, str]:
        state = self.store.load()
        if not state or not state.enabled:
            return {}
        return {
            key: proof.pairing_id
            for key, proof in state.device_proofs.items()
            if proof.pairing_id
            and (device := state.devices.get(key))
            and device.is_owner
            and not device.revoked
            and "chat.read" in device.scopes
        }

    def configure(self, device: str, data: dict[str, Any]) -> dict[str, Any]:
        pairing = self._owners().get(device)
        if not pairing or set(data) - {"token", "publicKey", "categories", "test", "disable"}:
            raise ValueError
        with closing(self._open()) as db, db:
            if data.get("disable") is True:
                db.execute("DELETE FROM devices WHERE device=?", (device,))
                return {"enabled": False}
            if data.get("test") is True:
                if not db.execute(
                    "SELECT 1 FROM devices WHERE device=? AND pairing=?", (device, pairing)
                ).fetchone():
                    raise ValueError
                db.execute(
                    "INSERT INTO queue VALUES (?,?,?,?,?,?,0,0)",
                    (device, secrets.token_hex(32), "", "test", time.time_ns() // 1000000, 0),
                )
                return {"queued": True}
            token = data.get("token")
            raw_categories = data.get("categories")
            if not isinstance(raw_categories, list):
                raise ValueError
            categories = cast(list[object], raw_categories)
            encoded = data.get("publicKey")
            if (
                not isinstance(token, str)
                or not 1 <= len(token) <= 4096
                or not isinstance(encoded, str)
                or len(encoded) > 1024
                or len(categories) > 4
                or any(k not in ("completed", "failed", "attention", "other") for k in categories)
            ):
                raise ValueError
            public = base64.b64decode(encoded, validate=True)
            key = serialization.load_der_public_key(public)
            if not isinstance(key, rsa.RSAPublicKey) or key.key_size != 2048:
                raise ValueError
            db.execute(
                "DELETE FROM devices WHERE device=? AND (pairing!=? OR public!=?)",
                (device, pairing, public),
            )
            db.execute(
                "DELETE FROM devices WHERE token=? AND device!=?",
                (token, device),
            )
            if "other" not in categories:
                db.execute("DELETE FROM queue WHERE device=? AND other=1", (device,))
            db.execute(
                """INSERT INTO devices VALUES (?,?,?,?,?,?)
                       ON CONFLICT(device) DO UPDATE SET token=excluded.token,
                       categories=excluded.categories""",
                (
                    device,
                    pairing,
                    token,
                    public,
                    secrets.token_bytes(32),
                    ",".join(str(k) for k in categories),
                ),
            )
            (secret,) = db.execute(
                "SELECT secret FROM devices WHERE device=?", (device,)
            ).fetchone()
            wrapped = key.encrypt(
                secret,
                padding.OAEP(
                    mgf=padding.MGF1(hashes.SHA1()), algorithm=hashes.SHA256(), label=None
                ),
            )
            return {"enabled": True, "wrapped": _b64(wrapped)}

    def _enqueue(self, chat: str, payload: dict[str, Any], source: str) -> None:
        event = notification_event(chat, payload)
        if (
            payload["event"] == "turn_end"
            and not event
            and payload.get("outcome") not in ("cancelled", "stopped", "interrupted")
        ):
            return
        with closing(self._open()) as db, db:
            if payload["event"] == "turn_end":
                # A delayed retry must not replace a more recent result.
                db.execute(
                    "DELETE FROM queue WHERE chat=? AND (kind='attention' OR attempts>0)"
                    " AND due IS NOT NULL AND id!=?",
                    (chat, event["id"] if event else ""),
                )
            elif not event:
                ref = payload.get("approval_id") or payload.get("recovery_id")
                if ref:
                    prior = notification_event(
                        chat,
                        {
                            "event": "external_approval",
                            "approval_id": ref,
                            "approval": {},
                        },
                    )
                    if prior:
                        db.execute("DELETE FROM queue WHERE id=?", (prior["id"],))
            if event:
                db.execute(
                    """INSERT OR IGNORE INTO queue (device,id,chat,kind,created,due,other)
                           SELECT device,?,?,?,?,0,device!=? FROM devices WHERE instr(categories,?)>0
                           AND (device=? OR instr(categories,'other')>0)""",
                    (
                        event["id"],
                        chat,
                        event["kind"],
                        time.time_ns() // 1000000,
                        source,
                        event["kind"],
                        source,
                    ),
                )

    async def publish(self, chat: str, payload: dict[str, Any], source: str = "") -> None:
        if payload["event"] not in ("turn_end", "external_approval", "recovery_state"):
            return
        try:
            await asyncio.to_thread(self._enqueue, chat, payload, source)
            self.wake.set()
        except Exception:
            logger.warning("The gateway could not queue an Android notification.")

    def _next(self) -> tuple[Any, ...] | None:
        owners = self._owners()
        with closing(self._open()) as db, db:
            for device, pairing in db.execute("SELECT device,pairing FROM devices").fetchall():
                if owners.get(device) != pairing:
                    db.execute("DELETE FROM devices WHERE device=?", (device,))
            now = time.time()
            db.execute("DELETE FROM queue WHERE created<?", ((now - TTL) * 1000,))
            db.execute("""DELETE FROM queue WHERE kind!='test' AND NOT EXISTS
                       (SELECT 1 FROM devices d WHERE d.device=queue.device
                        AND instr(d.categories,queue.kind)>0)""")
            return db.execute(
                """SELECT device,id,chat,kind,created,attempts,token,secret
                               FROM queue JOIN devices USING(device)
                               WHERE due<=? ORDER BY created LIMIT 1""",
                (now,),
            ).fetchone()

    def _finish(self, device: str, event_id: str, token: str, delay: float | None) -> None:
        with closing(self._open()) as db, db:
            if delay == -1:
                db.execute("DELETE FROM devices WHERE device=? AND token=?", (device, token))
            else:
                db.execute(
                    """UPDATE queue SET due=?, attempts=attempts+1
                           WHERE device=? AND id=?""",
                    (time.time() + delay if delay else None, device, event_id),
                )

    def _access(self) -> str:
        if not self.credentials.valid:
            transport = import_module("google.auth.transport.requests")
            self.credentials.refresh(transport.Request())
        return self.credentials.token

    async def _send(self, client: httpx.AsyncClient, row: tuple[Any, ...]) -> None:
        device, event_id, chat, kind, created, attempts, token, secret = row
        delay: float | None = min(60 * 2 ** min(attempts, 3), 480)
        try:
            access = await asyncio.to_thread(self._access)
            if row != await asyncio.to_thread(self._next):
                return
            body = json.dumps(
                {
                    "id": event_id,
                    "kind": kind,
                    "chatId": chat,
                    "created": created,
                    "expires": created + TTL * 1000,
                }
            ).encode()
            nonce = secrets.token_bytes(12)
            sealed = _b64(nonce + AESGCM(secret).encrypt(nonce, body, b"kohaku-push-v1"))
            project = self.credentials.project_id
            response = await client.post(
                f"https://fcm.googleapis.com/v1/projects/{project}/messages:send",
                headers={"Authorization": f"Bearer {access}"},
                json={
                    "message": {
                        "token": token,
                        "data": {"v1": sealed},
                        "android": {"priority": "high", "ttl": f"{TTL}s"},
                    }
                },
            )
            if response.is_success:
                delay = None
            elif _is_unregistered(response):
                delay = -1
            else:
                logger.warning(
                    "FCM rejected an Android notification (HTTP {}).", response.status_code
                )
                if response.status_code in (400, 403, 404):
                    delay = None
                elif response.headers.get("retry-after", "").isdigit():
                    delay = max(delay or 0, int(response.headers["retry-after"]))
        except Exception:
            logger.warning("The gateway could not deliver an Android notification.")
        await asyncio.to_thread(self._finish, device, event_id, token, delay)

    async def run(self) -> None:
        async with httpx.AsyncClient(timeout=10) as client:
            while True:
                self.wake.clear()
                try:
                    row = await asyncio.to_thread(self._next)
                    if row:
                        await self._send(client, row)
                        continue
                except Exception:
                    logger.warning("The Android notification queue is unavailable.")
                try:
                    await asyncio.wait_for(self.wake.wait(), timeout=30)
                except TimeoutError:
                    pass
