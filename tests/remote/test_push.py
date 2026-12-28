import asyncio
import base64
import copy
import json
from types import SimpleNamespace

import httpx
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from kohaku.remote.operations import mobile_frame_allowed
from kohaku.remote.push import AndroidPush, notification_event
from kohaku.remote.store import DeviceProofRecord, RemoteAccessStore


@pytest.mark.parametrize(
    ("outcome", "kind"),
    [("completed", "completed"), ("failed", "failed")],
)
def test_turn_notifications(outcome, kind):
    payload = {
        "event": "turn_end",
        "turn_id": "t1",
        "outcome": outcome,
        "failure_message": "private failure",
    }
    event = notification_event("chat1", payload)

    assert isinstance(event, dict)
    assert event["chatId"] == "chat1"
    assert event["kind"] == kind
    assert isinstance(event["id"], str) and event["id"]
    assert "private failure" not in repr(event)

    repeated = notification_event("chat1", {**payload, "failure_message": "other failure"})
    other_chat = notification_event("chat2", payload)
    other_turn = notification_event("chat1", {**payload, "turn_id": "t2"})

    assert repeated["id"] == event["id"]
    assert len({event["id"], other_chat["id"], other_turn["id"]}) == 3


def test_approval_notification():
    payload = {
        "event": "external_approval",
        "approval_id": "a1",
        "approval": {"text": "private approval"},
    }
    event = notification_event("chat1", payload)

    assert isinstance(event, dict)
    assert event["chatId"] == "chat1"
    assert event["kind"] == "attention"
    assert isinstance(event["id"], str) and event["id"]
    assert "private approval" not in repr(event)
    assert notification_event("chat1", payload)["id"] == event["id"]


@pytest.mark.parametrize(
    "payload",
    [
        {"event": "turn_end", "turn_id": "t1", "outcome": "stopped"},
        {"event": "external_approval", "approval_id": "a1", "approval": None},
        {"event": "delta", "text": "private"},
    ],
)
def test_non_notifiable_events(payload):
    assert notification_event("chat1", payload) is None


def test_mobile_push_requires_owner_scope():
    frame = {"type": "webui_request", "action": "mobile.push"}
    assert mobile_frame_allowed(("owner", "chat.read"), frame)
    assert not mobile_frame_allowed(("chat.read", "chat.write"), frame)


def test_turn_end_without_outcome_is_completed():
    event = notification_event("chat1", {"event": "turn_end", "turn_id": "t1"})

    assert isinstance(event, dict)
    assert event["chatId"] == "chat1"
    assert event["kind"] == "completed"
    assert isinstance(event["id"], str) and event["id"]


@pytest.fixture
def paired_phone(tmp_path):
    store = RemoteAccessStore(tmp_path)
    store.load_or_create()
    store.set_enabled(True)
    store.add_device(
        installation_id="phone",
        label="Phone",
        scopes=("owner", "chat.read", "chat.write", "media.read", "attachment.write"),
        refresh_token="",
        refresh_expires_at=0.0,
        proof=DeviceProofRecord(
            fingerprint="a" * 64,
            generation=1,
            origin="https://example.com",
            pairing_id="p1",
            cancel_digest="b" * 64,
        ),
    )

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = base64.b64encode(
        private_key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).decode("ascii")
    credentials = SimpleNamespace(valid=True, token="test", project_id="example")
    push = AndroidPush(tmp_path, credentials)
    return store, push, private_key, public_key


@pytest.mark.asyncio
async def test_android_push_delivers_one_encrypted_notification(paired_phone, monkeypatch):
    _, push, private_key, public_key = paired_phone
    configured = push.configure(
        "phone",
        {
            "token": "device-token",
            "publicKey": public_key,
            "categories": ["completed", "other"],
        },
    )
    assert configured["enabled"] is True
    key = private_key.decrypt(
        base64.b64decode(configured["wrapped"]),
        padding.OAEP(
            mgf=padding.MGF1(hashes.SHA1()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )

    requests = []
    first_send = asyncio.Event()
    second_send = asyncio.Event()

    async def post(client, url, *, headers, json):
        requests.append(json)
        first_send.set()
        if len(requests) > 1:
            second_send.set()
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    payload = {"event": "turn_end", "turn_id": "t"}
    await push.publish("chat", payload)
    await push.publish("chat", payload)
    task = asyncio.create_task(push.run())
    try:
        await asyncio.wait_for(first_send.wait(), timeout=5)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(second_send.wait(), timeout=1)

        assert len(requests) == 1
        message = requests[0]["message"]
        assert message["token"] == "device-token"
        ciphertext = base64.b64decode(message["data"]["v1"])
        plaintext = AESGCM(key).decrypt(
            ciphertext[:12], ciphertext[12:], b"kohaku-push-v1"
        )
        event = json.loads(plaintext)
        assert event["chatId"] == "chat"
        assert event["kind"] == "completed"
        assert isinstance(event["id"], str) and event["id"]

        unencrypted = copy.deepcopy(requests[0])
        del unencrypted["message"]["data"]["v1"]
        assert "chat" not in json.dumps(unencrypted)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["revoked", "opted_out", "no_other"])
async def test_queued_completion_not_delivered_after_access_changes(
    paired_phone, monkeypatch, change
):
    store, push, _, public_key = paired_phone
    registration = {
        "token": "fresh",
        "publicKey": public_key,
        "categories": ["completed", "other"],
    }
    push.configure("phone", registration)
    await push.publish("chat", {"event": "turn_end", "turn_id": "t"})

    if change == "revoked":
        store.revoke_device("phone")
    elif change == "opted_out":
        push.configure("phone", {"disable": True})
    else:
        push.configure("phone", {**registration, "categories": ["completed"]})

    posts = []

    async def capture_post(self, *args, **kwargs):
        posts.append((args, kwargs))
        return httpx.Response(
            200, json={"name": "test"}, request=httpx.Request("POST", "https://example.com")
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", capture_post)
    sender = asyncio.create_task(push.run())
    try:
        await asyncio.sleep(0.5)
        assert posts == []
    finally:
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)


@pytest.mark.asyncio
async def test_token_reassignment_on_repair(paired_phone, monkeypatch):
    store, push, _, public_key = paired_phone
    store.add_device(
        installation_id="phone2",
        label="Phone 2",
        scopes=("owner", "chat.read", "chat.write", "media.read", "attachment.write"),
        refresh_token="",
        refresh_expires_at=0.0,
        proof=DeviceProofRecord(
            fingerprint="c" * 64,
            generation=2,
            origin="https://example.com",
            pairing_id="p2",
            cancel_digest="d" * 64,
        ),
    )
    push.configure(
        "phone",
        {
            "token": "shared-token",
            "publicKey": public_key,
            "categories": ["completed", "other"],
        },
    )
    await push.publish("old-chat", {"event": "turn_end", "turn_id": "t-old"})

    reassigned = push.configure(
        "phone2",
        {
            "token": "shared-token",
            "publicKey": public_key,
            "categories": ["completed", "other"],
        },
    )
    assert reassigned["enabled"] is True
    assert isinstance(reassigned["wrapped"], str) and reassigned["wrapped"]

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key_2 = base64.b64encode(
        private_key.public_key().public_bytes(
            serialization.Encoding.DER,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )
    ).decode("ascii")
    reassigned_2 = push.configure(
        "phone2",
        {
            "token": "shared-token",
            "publicKey": public_key_2,
            "categories": ["completed", "other"],
        },
    )
    key = private_key.decrypt(
        base64.b64decode(reassigned_2["wrapped"]),
        padding.OAEP(
            mgf=padding.MGF1(hashes.SHA1()),
            algorithm=hashes.SHA256(),
            label=None,
        ),
    )
    await push.publish("new-chat", {"event": "turn_end", "turn_id": "t-new"})

    delivered = []
    sent = asyncio.Event()

    async def post(client, url, *, headers, json):
        delivered.append(json)
        sent.set()
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    sender = asyncio.create_task(push.run())
    try:
        await asyncio.wait_for(sent.wait(), timeout=5)
        await asyncio.sleep(0.2)
    finally:
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)

    assert len(delivered) == 1
    ciphertext = base64.b64decode(delivered[0]["message"]["data"]["v1"])
    event = json.loads(AESGCM(key).decrypt(ciphertext[:12], ciphertext[12:], b"kohaku-push-v1"))
    assert event["chatId"] == "new-chat"


@pytest.mark.asyncio
async def test_non_json_404_settles_without_deleting_device(paired_phone, monkeypatch):
    import sqlite3
    from contextlib import closing

    _, push, _, public_key = paired_phone
    push.configure(
        "phone",
        {
            "token": "device-token",
            "publicKey": public_key,
            "categories": ["completed", "other"],
        },
    )
    await push.publish("chat", {"event": "turn_end", "turn_id": "t-404"})

    attempted = asyncio.Event()

    async def post(client, url, *, headers, json):
        attempted.set()
        return httpx.Response(404, text="not found", request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    sender = asyncio.create_task(push.run())
    try:
        await asyncio.wait_for(attempted.wait(), timeout=5)
        await asyncio.sleep(0.2)
    finally:
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)

    with closing(sqlite3.connect(push.path)) as db:
        device_row = db.execute("SELECT device FROM devices WHERE device='phone'").fetchone()
        queue_row = db.execute("SELECT due, attempts FROM queue WHERE device='phone'").fetchone()
    assert device_row == ("phone",)
    assert queue_row is not None
    assert queue_row[0] is None
    assert queue_row[1] == 1


@pytest.mark.asyncio
async def test_mobile_push_http_guard_and_no_store(paired_phone):
    from kohaku.remote.edge import AccessIdentity
    from kohaku.webui.ws_http import (
        _WEBUI_MUTATION_PAYLOAD_ATTR,
        _WEBUI_MUTATION_REQUEST_ATTR,
        GatewayHTTPHandler,
    )

    _, push, _, _ = paired_phone
    handler = object.__new__(GatewayHTTPHandler)
    handler.settings_routes = SimpleNamespace(is_mutation_path=lambda _path: False)
    handler.android_push = push
    assert handler._is_webui_mutation_path("/api/mobile/push") is True

    identity = AccessIdentity(
        installation_id="phone",
        scopes=("owner", "chat.read"),
        expires_at=9999999999.0,
        generation=1,
    )
    connection = SimpleNamespace(mobile_identity=identity)
    request = SimpleNamespace(
        path="/api/mobile/push",
        **{_WEBUI_MUTATION_REQUEST_ATTR: True, _WEBUI_MUTATION_PAYLOAD_ATTR: {"disable": True}},
    )
    response = await handler._dispatch_resolved(connection, request, "/api/mobile/push")
    assert response.status_code == 200
    assert response.headers.get("Cache-Control") == "no-store"

    handler.android_push = None
    disabled_response = await handler._dispatch_resolved(connection, request, "/api/mobile/push")
    assert disabled_response.status_code == 200
    assert disabled_response.headers.get("Cache-Control") == "no-store"
