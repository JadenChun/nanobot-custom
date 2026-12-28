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


@pytest.mark.asyncio
async def test_android_push_delivers_one_encrypted_notification(tmp_path, monkeypatch):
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
