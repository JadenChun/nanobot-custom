"""WP-4A regression tests for schema-addressed media extraction and typed media_artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from kohaku.agent.tools.base import ToolResult
from kohaku.agent.tools.execution import KnownToolResult
from kohaku.agent.tools.image_generation import ImageGenerationTool, ImageGenerationToolConfig
from kohaku.attachments._inventory import References
from kohaku.attachments._media import MediaRetentionError
from kohaku.attachments.store import AttachmentStore
from kohaku.session.execution_owner import acquire_execution
from kohaku.session.source_projection import source_nodes
from kohaku.session.turn_writer import SourceTurnWriter
from kohaku.utils.artifacts import store_generated_image_artifact
from tests.attachments.test_media_publication_retention import PNG, backend_store, publish


async def test_colliding_tool_args_deep_json_and_phantom_media_never_fail_turn_or_lease(
    tmp_path: Path,
) -> None:
    backend, store = backend_store(tmp_path)
    media_root = store.media_root
    deep_payload: Any = {"leaf": "artifact:phantom_99", "sha256": "short"}
    for _ in range(95):
        deep_payload = {"nested": deep_payload}
    deep_text = json.dumps(deep_payload)
    phantom_shell = f"{deep_text}\n{media_root}/nonexistent/phantom_file.png\n"

    base = publish(backend, "telegram:wp4-collide", [{"role": "user", "content": "start"}])
    async with acquire_execution(backend, base.state.session_key, run_id="run-collide") as owner:
        writer = SourceTurnWriter(backend.source, owner, run_id="run-collide")
        writer.begin_tool_batch({
            "role": "assistant",
            "content": "running tools",
            "tool_calls": [
                {
                    "id": "call-collide",
                    "type": "function",
                    "function": {
                        "name": "weird_tool",
                        "arguments": {
                            "sha256": "short",
                            "artifacts": {"a": 1},
                            "media": "video",
                            "note": "artifact: bad",
                        },
                    },
                }
            ],
        })
        await writer.record_tool_result(
            KnownToolResult(
                ordinal=0,
                tool_call_id="call-collide",
                name="weird_tool",
                raw_result=phantom_shell,
                result=phantom_shell,
                event={"role": "tool", "tool_call_id": "call-collide", "name": "weird_tool", "status": "ok"},
                dispatched=True,
            )
        )

    # Lease acquire/close and GC inventory all succeed without MediaRetentionError.
    async with acquire_execution(backend, base.state.session_key, run_id="run-collide-2"):
        pass

    with store.custody.maintenance() as (_gate, evidence):
        assert evidence.complete, evidence.reasons

    # Corrupted declared attachments still fail closed.
    refs = References(root=media_root)
    with pytest.raises(MediaRetentionError):
        refs.scan({"role": "user", "attachments": [{"path": ""}]})


async def test_lease_acquire_and_close_bypass_media_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend, _store = backend_store(tmp_path)
    snapshot = publish(backend, "telegram:wp4-lease", [{"role": "user", "content": "hello"}])

    def _forbidden_publication(*args: object, **kwargs: object) -> object:
        raise AssertionError("AttachmentStore.publication must not run on lease acquire/close")

    monkeypatch.setattr(AttachmentStore, "publication", _forbidden_publication)
    async with acquire_execution(backend, snapshot.state.session_key, run_id="lease-check"):
        pass


def test_publication_streaming_verifier_allows_large_video_over_64mib(tmp_path: Path) -> None:
    backend, store = backend_store(tmp_path)
    video_dir = store.media_root / "generated" / "2026-12-05"
    video_dir.mkdir(parents=True, exist_ok=True)
    video_path = video_dir / "big_video.mp4"
    with video_path.open("wb") as handle:
        handle.truncate(65 * 1024 * 1024)
    digest = hashlib.sha256()
    with video_path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    sha256_hex = digest.hexdigest()

    snap = publish(
        backend,
        "telegram:wp4-big-video",
        [{
            "role": "assistant",
            "content": "rendered video",
            "media_artifacts": [{
                "version": 1,
                "kind": "video",
                "path": str(video_path),
                "sha256": sha256_hex,
                "bytes": 65 * 1024 * 1024,
            }],
        }],
    )
    assert len(snap.events) == 1


async def test_image_generation_partial_failure_persists_typed_media_artifacts_and_protects_gc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend, store = backend_store(tmp_path)
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)

    tool = ImageGenerationTool(
        workspace=workspace,
        config=ImageGenerationToolConfig(enabled=True),
        media_root=store.media_root,
    )
    first = store_generated_image_artifact(PNG, prompt="partial", model="fixture", media_root=store.media_root)

    calls = 0

    def _fake_store_artifact(*args: object, **kwargs: object) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return first
        raise OSError("disk full on second image")

    fake_provider = SimpleNamespace(
        generate=AsyncMock(return_value=SimpleNamespace(images=["data:image/png;base64,a", "data:image/png;base64,b"], text="", raw={})),
    )
    monkeypatch.setattr(tool, "_provider_client", lambda: fake_provider)
    monkeypatch.setattr(
        "kohaku.agent.tools.image_generation.store_generated_image_artifact",
        _fake_store_artifact,
    )

    result = await tool.execute(prompt="two images", count=2)
    assert isinstance(result, ToolResult)
    assert result.is_error is True
    assert len(result.media_artifacts) == 1
    assert result.media_artifacts[0]["sha256"] == first["sha256"]

    # Record via SourceTurnWriter -> canonical event retains media_artifacts,
    # source_nodes hides it from LLM messages, and GC custody protects the file.
    base = publish(backend, "telegram:wp4-partial-img", [{"role": "user", "content": "draw"}])
    async with acquire_execution(backend, base.state.session_key, run_id="run-partial") as owner:
        writer = SourceTurnWriter(backend.source, owner, run_id="run-partial")
        writer.begin_tool_batch({
            "role": "assistant",
            "content": "generating",
            "tool_calls": [{
                "id": "call-img",
                "type": "function",
                "function": {"name": "generate_image", "arguments": '{"prompt":"two images"}'},
            }],
        })
        await writer.record_tool_result(
            KnownToolResult(
                ordinal=0,
                tool_call_id="call-img",
                name="generate_image",
                raw_result="opaque non-json summary",
                result="opaque non-json summary",
                event={
                    "role": "tool",
                    "tool_call_id": "call-img",
                    "name": "generate_image",
                    "content": "opaque non-json summary",
                    "status": "error",
                    "media_artifacts": list(result.media_artifacts),
                },
                dispatched=True,
            )
        )

    snap = backend.source.load_source_snapshot(base.state.session_key)
    tool_ev = snap.events[-1]
    assert "media_artifacts" in tool_ev
    assert tool_ev["media_artifacts"][0]["path"] == first["path"]
    assert store.custody.records("pending") == []

    # LLM projection excludes internal media_artifacts field.
    projected = source_nodes(snap.events)
    assert all("media_artifacts" not in node.message for node in projected)

    with store.custody.maintenance() as (_gate, evidence):
        assert evidence.complete, evidence.reasons
        assert Path(first["path"]) in evidence.paths


def test_generated_assets_index_acquires_fence_and_acknowledges_pending_pin(
    tmp_path: Path,
) -> None:
    store = AttachmentStore(tmp_path / "media")
    asset = tmp_path / "media" / "generated" / "gen-001.png"
    asset.parent.mkdir(parents=True, exist_ok=True)
    raw = b"\x89PNG\r\n\x1a\n" + b"gen-asset-bytes"
    asset.write_bytes(raw)
    import hashlib

    sha = hashlib.sha256(raw).hexdigest()
    pub_id = "media_" + "b" * 32
    with store.custody.fence(create=True) as gate:
        store.custody.pin(gate, publication_id=pub_id, path=asset, sha256=sha)
    assert len(store.custody.records("pending")) == 1

    generated_index = {
        "version": 1,
        "sessionKey": "websocket:gen-test",
        "signature": ["sig-1"],
        "groups": [{
            "id": "group-1",
            "artifacts": [{
                "id": pub_id,
                "path": str(asset),
                "sha256": sha,
            }],
        }],
    }
    with store.publication(generated_index):
        pass
    assert store.custody.records("pending") == []


def test_dict_tool_event_result_and_phantom_media_path_with_pending_pin_do_not_fail(
    tmp_path: Path,
) -> None:
    store = AttachmentStore(tmp_path / "media")
    # Plant an unrelated pending pin so has_pending_pins=True.
    real_asset = tmp_path / "media" / "generated" / "real.png"
    real_asset.parent.mkdir(parents=True, exist_ok=True)
    real_bytes = b"\x89PNG\r\n\x1a\n" + b"real"
    real_asset.write_bytes(real_bytes)
    import hashlib

    real_sha = hashlib.sha256(real_bytes).hexdigest()
    with store.custody.fence(create=True) as gate:
        store.custody.pin(gate, publication_id="media_" + "c" * 32, path=real_asset, sha256=real_sha)

    phantom = str(tmp_path / "media" / "does-not-exist.png")
    # 1. Dict tool_events[*]["result"] with colliding "artifacts" key + phantom media path.
    webui_row = {
        "role": "assistant",
        "content": "checked build outputs",
        "tool_events": [{
            "name": "mcp_inspect",
            "result": {
                "artifacts": ["dist/pkg-1.0.whl"],
                "media_artifacts": [{"path": phantom}],
            },
        }],
    }
    with store.publication(webui_row):
        pass

    # 2. Canonical tool output JSON mentioning phantom media path while unrelated pin exists.
    canonical_event = {
        "_event_id": "evt-phantom-1",
        "role": "tool",
        "tool_call_id": "tc-1",
        "name": "read_file",
        "content": f'{{"path": "{phantom}"}}',
    }
    with store.publication([canonical_event]):
        pass

    # Unrelated pending pin remains untouched.
    assert len(store.custody.records("pending")) == 1


def test_gc_preserves_legacy_session_header_media_and_fails_closed_on_malformed_records(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    from kohaku.attachments._inventory import (
        References,
        extract_canonical_source_references,
        extract_webui_transcript_references,
    )
    from kohaku.attachments._media import MediaRetentionError

    media_root = tmp_path / "media"
    media_root.mkdir(parents=True, exist_ok=True)
    legacy_asset = media_root / "uploads" / "legacy-pending.png"
    legacy_asset.parent.mkdir(parents=True, exist_ok=True)
    legacy_asset.write_bytes(b"\x89PNG\r\n\x1a\nlegacy")

    # 1. Fail-closed GC checks on unbound/malformed context_checkpoint, _artifact_read, media_urls, display_message.
    refs = References(media_root)
    with pytest.raises(MediaRetentionError):
        extract_canonical_source_references(
            {"metadata": {"context_checkpoint": {"artifact_references": ["not-an-artifact"]}}},
            [],
            references=refs,
            mode="gc",
        )
    with pytest.raises(MediaRetentionError):
        extract_canonical_source_references(
            None,
            [{"role": "tool", "_artifact_read": {"artifact_id": "bad/id"}}],
            references=refs,
            mode="gc",
        )
    with pytest.raises(MediaRetentionError):
        extract_webui_transcript_references(
            {"role": "assistant", "media_urls": "not-a-list"},
            references=refs,
            mode="gc",
        )
    with pytest.raises(MediaRetentionError):
        extract_webui_transcript_references(
            {"role": "assistant", "display_message": "not-a-mapping"},
            references=refs,
            mode="gc",
        )

    # Valid checkpoint artifact reference is extracted into references.artifacts in GC mode.
    good_refs = References(media_root)
    aid = "a" * 32
    extract_canonical_source_references(
        {"metadata": {"context_checkpoint": {"artifact_references": [f"artifact:{aid}"]}}},
        [],
        references=good_refs,
        mode="gc",
    )
    assert aid in good_refs.artifacts

    # 2. Retained legacy session header pending_user_followups media is preserved by inventory().
    _backend, store = backend_store(tmp_path / "legacy-gc")
    legacy_asset = store.media_root / "uploads" / "legacy-pending.png"
    legacy_asset.parent.mkdir(parents=True, exist_ok=True)
    legacy_asset.write_bytes(b"\x89PNG\r\n\x1a\nlegacy")
    legacy_key = "cli:legacy"
    header = {
        "_type": "metadata",
        "key": legacy_key,
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
        "metadata": {
            "pending_user_followups": [{"content": "hi", "media": [str(legacy_asset)]}],
        },
        "last_consolidated": 0,
    }
    msg = {"role": "user", "content": "hello"}
    legacy_bytes = (json.dumps(header) + "\n" + json.dumps(msg) + "\n").encode("utf-8")
    monkeypatch.setattr(
        "kohaku.session.session_mode.inspect_retained_media_records",
        lambda _root, _ws, _mode_files: (("legacy", legacy_key, legacy_bytes),),
    )
    with store.custody.maintenance() as (_gate, ev):
        assert ev.complete, ev.reasons
        assert legacy_asset in ev.paths
