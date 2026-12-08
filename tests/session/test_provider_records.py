"""Provider reasoning sidecar: bounded, origin-bound, tag-checked, best-effort."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from kohaku.session import provider_records as pr
from kohaku.session.manager import JsonlSessionStore

ORIGIN = ("incarnation-a", 0)
KEY = "websocket:unit"


@pytest.fixture
def backend(tmp_path: Path) -> JsonlSessionStore:
    return JsonlSessionStore(tmp_path)


def payload(
    secret: str = "SECRET", *, provider: str = "openai", model: str = "gpt-6.1-sol",
) -> dict:
    return {
        "provider": provider,
        "model": model,
        "items": [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": secret}],
    }


def read(backend, *, origin=ORIGIN, provider="openai", model="gpt-6.1-sol", exclude=()):
    return pr.read_replay_payloads(
        backend, KEY, origin=origin, provider=provider, model=model, exclude_event_ids=exclude,
    )


def lines(backend) -> list[dict]:
    path = pr.records_path(backend, KEY)
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_round_trip_and_private_modes(backend):
    assert pr.append_record(backend, KEY, "evt-1", payload("ONE"), origin=ORIGIN)
    assert pr.append_record(backend, KEY, "evt-2", payload("TWO"), origin=ORIGIN)

    got = read(backend)
    assert set(got) == {"evt-1", "evt-2"}
    assert got["evt-1"] == payload("ONE")
    record = lines(backend)[0]
    assert record["v"] == 1 and record["kind"] == "reasoning" and record["event_id"] == "evt-1"
    assert record["origin"] == {"incarnation": ORIGIN[0], "generation": ORIGIN[1]}
    assert record["created_at"]

    path = pr.records_path(backend, KEY)
    assert path.parent.name == ".provider-records" and path.suffix == ".jsonl"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_other_route_tag_is_never_returned(backend):
    pr.append_record(backend, KEY, "evt-1", payload(), origin=ORIGIN)
    assert read(backend, provider="other") == {}
    assert read(backend, model="gpt-5.4") == {}
    assert set(read(backend)) == {"evt-1"}


def test_newest_record_per_event_wins(backend):
    pr.append_record(backend, KEY, "evt-1", payload("OLD"), origin=ORIGIN)
    pr.append_record(backend, KEY, "evt-1", payload("NEW"), origin=ORIGIN)
    assert read(backend)["evt-1"]["items"][0]["encrypted_content"] == "NEW"


def test_stale_origin_is_ignored_and_dropped_on_next_write(backend):
    pr.append_record(backend, KEY, "evt-old", payload("OLD"), origin=ORIGIN)
    fresh = ("incarnation-b", 1)

    assert read(backend, origin=fresh) == {}  # never applied to a new origin
    assert pr.append_record(backend, KEY, "evt-new", payload("NEW"), origin=fresh)

    assert [r["event_id"] for r in lines(backend)] == ["evt-new"]
    assert "OLD" not in pr.records_path(backend, KEY).read_text()


def test_generation_change_orphans_records(backend):
    pr.append_record(backend, KEY, "evt-1", payload(), origin=("same", 0))
    assert read(backend, origin=("same", 1)) == {}


def test_oversized_record_is_skipped(backend):
    big = payload("X" * (pr.MAX_RECORD_BYTES + 10))
    assert pr.append_record(backend, KEY, "evt-big", big, origin=ORIGIN) is False
    assert not pr.records_path(backend, KEY).exists()


def test_file_cap_evicts_oldest_first(backend):
    blob = "Y" * 200_000
    count = 45  # ~9 MB offered against an 8 MB cap
    for index in range(count):
        assert pr.append_record(backend, KEY, f"evt-{index}", payload(blob), origin=ORIGIN)
    path = pr.records_path(backend, KEY)
    assert path.stat().st_size <= pr.MAX_FILE_BYTES
    ids = [r["event_id"] for r in lines(backend)]
    assert ids[-1] == f"evt-{count - 1}"
    assert "evt-0" not in ids and ids == sorted(ids, key=lambda i: int(i.split("-")[1]))
    assert set(read(backend)) == set(ids)


def test_damaged_lines_and_torn_tail_are_ignored(backend):
    pr.append_record(backend, KEY, "evt-1", payload("ONE"), origin=ORIGIN)
    path = pr.records_path(backend, KEY)
    with open(path, "ab") as handle:
        handle.write(b"not json\n")
        handle.write(b'{"v":2,"event_id":"x"}\n')
        handle.write(b'{"v":1,"event_id":"torn"')  # crash mid-append, no newline
    assert set(read(backend)) == {"evt-1"}

    # The next append must not merge into the torn line.
    assert pr.append_record(backend, KEY, "evt-2", payload("TWO"), origin=ORIGIN)
    assert set(read(backend)) == {"evt-1", "evt-2"}
    assert all(line.endswith("\n") for line in path.read_text().splitlines(keepends=True))


def test_records_without_replayable_items_are_rejected(backend):
    empty = {"provider": "openai", "model": "m", "items": [{"type": "reasoning", "summary": []}]}
    assert pr.append_record(backend, KEY, "evt-1", empty, origin=ORIGIN) is False
    assert pr.append_record(backend, KEY, "", payload(), origin=ORIGIN) is False
    assert pr.append_record(backend, KEY, "evt-1", {"items": "x"}, origin=ORIGIN) is False
    assert not pr.records_path(backend, KEY).exists()


def test_covered_events_are_excluded_and_garbage_collected(backend):
    for name in ("covered", "live"):
        pr.append_record(backend, KEY, name, payload(name), origin=ORIGIN)
    assert set(read(backend, exclude={"covered"})) == {"live"}
    assert [r["event_id"] for r in lines(backend)] == ["live"]  # lazily dropped


def test_prune_removes_file_when_nothing_is_left(backend):
    pr.append_record(backend, KEY, "evt-1", payload(), origin=ORIGIN)
    assert pr.prune_records(backend, KEY, origin=ORIGIN, drop_event_ids={"evt-1"})
    assert not pr.records_path(backend, KEY).exists()
    assert pr.prune_records(backend, KEY, origin=ORIGIN) is False


def test_remove_records_is_idempotent(backend):
    pr.append_record(backend, KEY, "evt-1", payload(), origin=ORIGIN)
    pr.remove_records(backend, KEY)
    pr.remove_records(backend, KEY)
    assert not pr.records_path(backend, KEY).exists()


def test_write_failure_never_raises(backend, monkeypatch):
    def boom(fd):
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", boom)
    assert pr.append_record(backend, KEY, "evt-1", payload(), origin=ORIGIN) is False


def test_symlinked_directory_is_refused_without_raising(backend, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (backend.sessions_dir / ".provider-records").symlink_to(outside)
    assert pr.append_record(backend, KEY, "evt-1", payload(), origin=ORIGIN) is False
    assert list(outside.iterdir()) == []
    assert read(backend) == {}


def test_symlinked_file_is_never_read_or_written(backend, tmp_path):
    pr.append_record(backend, KEY, "evt-0", payload("REAL"), origin=ORIGIN)
    path = pr.records_path(backend, KEY)
    target = tmp_path / "elsewhere.jsonl"
    target.write_text(path.read_text())
    path.unlink()
    path.symlink_to(target)
    assert read(backend) == {}
    assert pr.append_record(backend, KEY, "evt-1", payload(), origin=ORIGIN) is False
    assert "evt-1" not in target.read_text()


def test_attach_payloads_targets_assistant_messages_only():
    from types import SimpleNamespace

    nodes = [
        SimpleNamespace(event_id="a", message={"role": "assistant", "content": "x"}),
        SimpleNamespace(event_id="u", message={"role": "user", "content": "x"}),
        SimpleNamespace(event_id="b", message={"role": "assistant", "content": "y"}),
    ]
    attached = pr.attach_payloads(nodes, {"a": payload("A"), "u": payload("U")})
    assert attached == 1
    assert nodes[0].message[pr.REASONING_REPLAY_KEY] == payload("A")
    assert pr.REASONING_REPLAY_KEY not in nodes[1].message
    assert pr.REASONING_REPLAY_KEY not in nodes[2].message
    # The attached payload is a copy, not an alias of the store's data.
    assert nodes[0].message[pr.REASONING_REPLAY_KEY] is not payload("A")
